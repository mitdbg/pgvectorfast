/*
 * Unified MorphCache Cache for pgvectorfast HNSW layer-0 search.
 *
 * Shares the exact hnsw.morph_cache_size shared-memory bulk arena with the
 * existing distance-filter cache (zero extra RAM, dynamic runtime switching via
 * hnsw.enable_morphcache).
 *
 * Region 1 (HashDir): 2-choice 16-way set-associative directory (256B/set).
 * Region 2 (MorphCache): Byte-packed variable-length log-structured ring buffer
 *   storing [64B HnswMorphCacheRecHdr | MorphCache L1 | optional L2 | optional
 *   Elias-Fano compressed layer-0 neighbor TIDs].
 */
#ifndef HNSWMORPHCACHE_H
#define HNSWMORPHCACHE_H

#include "postgres.h"
#include "hnsw.h"
#include "hnswdistfilter.h"
#include "port/atomics.h"
#include "storage/lwlock.h"
#include "storage/s_lock.h"

#define HNSW_MORPHCACHE_DIR_WAYS			16
#define HNSW_MORPHCACHE_MAGIC4_REC		0x0AU
#define HNSW_MORPHCACHE_MAGIC2_REC		0x02U
#define HNSW_MORPHCACHE_MAGIC4_PAD		0x05U
#define HNSW_MORPHCACHE_MAGIC5_PAD		0x0DU

/*
 * Max 1-byte exact record size (fits in 11-bit rec_bytes field: up to 2047B).
 * 40B hdr + <=4B inline scalar + <=106B top + 512B L1 + 8B L2hdr + 512B L2 + ~700B EF Adj <= 2040B.
 */
#define HNSW_MORPHCACHE_MAX_REC_BYTES		2040

/* Compact 2-bit record flags stored in HnswMorphCacheRecHdr.frame_word (R_ACTIVE is pca_blocks > 0) */
#define HNSW_MORPHCACHE_F2_USES_MU		0x01U
#define HNSW_MORPHCACHE_F2_HAS_ADJ		0x02U

/*
 * Packed 64-bit metadata in HnswMorphCacheDirSet.meta[way] (1-byte exact granularity):
 *   bits  0..46 (47b): ring_off   (up to 128 TB monotonic logical byte offset)
 *   bits 47..57 (11b): rec_bytes  (exact byte length 1..2047; always nonzero)
 *   bit  58     ( 1b): has_adj    (1 if compressed layer-0 Adj present)
 *   bits 59..60 ( 2b): tier       (0=Q25, 1=Q50, 2=L1, 3=L2)
 *   bits 61..62 ( 2b): hits       (0..3 saturating hit counter for CLOCK rescue)
 *   bit  63     ( 1b): popped     (1 if node was popped/expanded)
 */
#define HNSW_MORPHCACHE_META_OFF_MASK		UINT64CONST(0x00007FFFFFFFFFFF)
#define HNSW_MORPHCACHE_META_LEN_SHIFT	47
#define HNSW_MORPHCACHE_META_LEN_MASK		UINT64CONST(0x7FF)
#define HNSW_MORPHCACHE_META_HAS_ADJ		(UINT64CONST(1) << 58)
#define HNSW_MORPHCACHE_META_TIER_SHIFT	59
#define HNSW_MORPHCACHE_META_TIER_MASK	UINT64CONST(0x3)
#define HNSW_MORPHCACHE_META_HITS_SHIFT	61
#define HNSW_MORPHCACHE_META_HITS_MASK	UINT64CONST(0x3)
#define HNSW_MORPHCACHE_META_POPPED		(UINT64CONST(1) << 63)

static inline uint64
HnswMorphCachePackMeta(uint64 ring_off, uint32 rec_bytes, bool has_adj, uint8 tier, uint8 hits, bool popped)
{
	return (ring_off & HNSW_MORPHCACHE_META_OFF_MASK) |
		(((uint64) (rec_bytes & 0x7FFU)) << HNSW_MORPHCACHE_META_LEN_SHIFT) |
		(has_adj ? HNSW_MORPHCACHE_META_HAS_ADJ : UINT64CONST(0)) |
		(((uint64) (tier & 3U)) << HNSW_MORPHCACHE_META_TIER_SHIFT) |
		(((uint64) (hits & 3U)) << HNSW_MORPHCACHE_META_HITS_SHIFT) |
		(popped ? HNSW_MORPHCACHE_META_POPPED : UINT64CONST(0));
}

static inline uint64
HnswMorphCacheMetaOff(uint64 meta)
{
	return (meta & HNSW_MORPHCACHE_META_OFF_MASK);
}

static inline uint32
HnswMorphCacheMetaRecBytes(uint64 meta)
{
	return (uint32) ((meta >> HNSW_MORPHCACHE_META_LEN_SHIFT) & HNSW_MORPHCACHE_META_LEN_MASK);
}

static inline bool
HnswMorphCacheMetaHasAdj(uint64 meta)
{
	return (meta & HNSW_MORPHCACHE_META_HAS_ADJ) != 0;
}

static inline uint8
HnswMorphCacheMetaTier(uint64 meta)
{
	return (uint8) ((meta >> HNSW_MORPHCACHE_META_TIER_SHIFT) & HNSW_MORPHCACHE_META_TIER_MASK);
}

static inline uint8
HnswMorphCacheMetaHits(uint64 meta)
{
	return (uint8) ((meta >> HNSW_MORPHCACHE_META_HITS_SHIFT) & HNSW_MORPHCACHE_META_HITS_MASK);
}

static inline bool
HnswMorphCacheMetaPopped(uint64 meta)
{
	return (meta & HNSW_MORPHCACHE_META_POPPED) != 0;
}

/* 256-byte (4 cache lines) 16-way set-associative directory bucket */
typedef struct HnswMorphCacheDirSet
{
	uint64		tags[HNSW_MORPHCACHE_DIR_WAYS];		/* 128 B: 0 = empty, else (h | 1) */
	pg_atomic_uint64 meta[HNSW_MORPHCACHE_DIR_WAYS];	/* 128 B: packed ring_off + flags */
}			HnswMorphCacheDirSet;

/*
 * 40-byte zero-collision compact MorphCache record header (saves 24 B vs 64 B).
 *
 * Zero-padding 1-byte exact layout:
 *   [40B HnswMorphCacheRecHdr]
 *   [optional 4B dot_x_mu  (fp32) iff is_l2 (unconditional so qp->q_uses_mu always works)]
 *   [L1 payload: optional adaptive 32-dim PCA blocks (34B i8 block0 / 18B i4 blocks)
 *                + exact HnswMorphCacheTierResBytes(dim, tier) 1-bit residual]
 *   [optional L2 section: 8B HnswMorphCacheL2Hdr + exact l1_res_bytes 2nd-bit residual iff tier == L2]
 *   [optional Adj section: 6B HnswMorphCacheAdjHdr (w/ nb_gen16) + Elias-Fano bits iff HAS_ADJ]
 *
 * frame_word (bytes 0..3):
 *   Record (magic4 == 0xA && magic2 == 0x2):
 *     bits  0..10 (11b): rec_bytes (exact 1-byte length, up to 2047 B)
 *     bits 11..14 ( 4b): magic4 (0xA)
 *     bits 15..20 ( 6b): adj_count - 1 when HAS_ADJ (1..64), else 0
 *     bits 21..22 ( 2b): flags2 (USES_MU | HAS_ADJ)
 *     bits 23..24 ( 2b): tier (0=Q25, 1=Q50, 2=L1, 3=L2)
 *     bit  25     ( 1b): is_l2
 *     bits 26..28 ( 3b): pca_blocks (0..5; R_ACTIVE iff pca_blocks > 0)
 *     bit  29     ( 1b): block0_i8 (1 iff block 0 uses signed i8 instead of 4-bit)
 *     bits 30..31 ( 2b): magic2 (0x2)
 *   Pad sentinel (magic4 == 0x5 && magic5 == 0x0D && bits 0..10 == 0):
 *     bits  0..10 (11b): 0
 *     bits 11..14 ( 4b): magic4 (0x5)
 *     bits 15..26 (12b): sliver (exact 1-byte sliver, 4..4095 B)
 *     bits 27..31 ( 5b): magic5 (0x0D)
 *
 * nb_meta (bytes 24..27):
 *     bits  0..11 (12b): neighborOffno (1..4095)
 *     bits 12..15 ( 4b): level (0..15)
 *     bits 16..23 ( 8b): version (0..255)
 *     bits 24..31 ( 8b): basis_epoch8 (0 if epoch==0, else ((epoch-1)%255)+1)
 */
typedef struct HnswMorphCacheRecHdr
{
	uint32		frame_word;		/* 0..3 */
	Oid			dbOid;			/* 4..7 */
	RelFileNumber relNode;		/* 8..11 */
	BlockNumber blkno;			/* 12..15 */
	BlockNumber neighborPage;	/* 16..19 */
	OffsetNumber offno;			/* 20..21 */
	uint16		dim;			/* 22..23 */
	uint32		nb_meta;		/* 24..27: offno:12 | level:4 | version:8 | ep8:8 */
	uint16		elem_gen16;		/* 28..29: (uint16)(blk_gen(blkno) >> 16) */
	uint16		norm2_res_bf16;	/* 30..31: bfloat16(norm2_res) */
	float		scale_res;		/* 32..35: fp32 1-bit residual scale */
	float		scalar0;		/* 36..39: half_norm2_x (L2) or dot_x_mu (cos/IP) */
}			HnswMorphCacheRecHdr;

/* 6-byte Elias-Fano adjacency block header (only present when HAS_ADJ is set) */
typedef struct HnswMorphCacheAdjHdr
{
	uint16		upper_bytes;	/* byte length of upper unary bitvector */
	uint16		nb_gen16;		/* (uint16)(blk_gen(neighborPage) >> 16) */
	uint8		off_shift;		/* bits reserved for (offno - 1) */
	uint8		low_bits;		/* Elias-Fano low bit width (0..44) */
}			HnswMorphCacheAdjHdr;

static inline uint32
HnswMorphCachePackFrameWord(uint32 rec_bytes, uint8 adj_count, uint8 sp_flags,
					  uint8 tier, bool is_l2, uint8 pca_blocks, bool block0_i8)
{
	uint32		f2 = ((sp_flags & HNSW_SPECTRAL_FLAG_USES_MU) ? HNSW_MORPHCACHE_F2_USES_MU : 0U) |
		((sp_flags & HNSW_MORPHCACHE_FLAG_HAS_ADJ) ? HNSW_MORPHCACHE_F2_HAS_ADJ : 0U);
	uint32		ac_m1 = (adj_count > 0) ? ((uint32) (adj_count - 1U) & 0x3FU) : 0U;
	uint32		pb = ((uint32) pca_blocks & 0x07U);

	return (rec_bytes & 0x7FFU) |
		((uint32) HNSW_MORPHCACHE_MAGIC4_REC << 11) |
		(ac_m1 << 15) |
		(f2 << 21) |
		(((uint32) (tier & 3U)) << 23) |
		(is_l2 ? (1U << 25) : 0U) |
		(pb << 26) |
		((pb > 0 && block0_i8) ? (1U << 29) : 0U) |
		((uint32) HNSW_MORPHCACHE_MAGIC2_REC << 30);
}

static inline uint32
HnswMorphCachePackPadWord(uint32 sliver)
{
	return ((uint32) HNSW_MORPHCACHE_MAGIC4_PAD << 11) |
		((sliver & 0xFFFU) << 15) |
		((uint32) HNSW_MORPHCACHE_MAGIC5_PAD << 27);
}

static inline bool
HnswMorphCacheFrameIsRec(uint32 fw)
{
	return (((fw >> 11) & 0x0FU) == HNSW_MORPHCACHE_MAGIC4_REC) &&
		(((fw >> 30) & 0x03U) == HNSW_MORPHCACHE_MAGIC2_REC);
}

static inline bool
HnswMorphCacheFrameIsPad(uint32 fw)
{
	return ((fw & 0x7FFU) == 0U) &&
		(((fw >> 11) & 0x0FU) == HNSW_MORPHCACHE_MAGIC4_PAD) &&
		(((fw >> 27) & 0x1FU) == HNSW_MORPHCACHE_MAGIC5_PAD);
}

static inline uint32
HnswMorphCacheFrameRecBytes(uint32 fw)
{
	return (fw & 0x7FFU);
}

static inline uint32
HnswMorphCacheFramePadSliver(uint32 fw)
{
	return ((fw >> 15) & 0xFFFU);
}

static inline uint8
HnswMorphCacheFrameTier(uint32 fw)
{
	return (uint8) ((fw >> 23) & 3U);
}

static inline uint8
HnswMorphCacheFramePcaBlocks(uint32 fw)
{
	return (uint8) ((fw >> 26) & 0x07U);
}

static inline bool
HnswMorphCacheFrameBlock0I8(uint32 fw)
{
	return ((fw >> 29) & 1U) != 0;
}

static inline uint8
HnswMorphCacheFrameSpFlags(uint32 fw)
{
	uint32		f2 = (fw >> 21) & 0x03U;
	uint8		tier = HnswMorphCacheFrameTier(fw);
	uint8		pb = HnswMorphCacheFramePcaBlocks(fw);

	return (uint8) (((pb > 0) ? HNSW_SPECTRAL_FLAG_R_ACTIVE : 0U) |
					((f2 & HNSW_MORPHCACHE_F2_USES_MU) ? HNSW_SPECTRAL_FLAG_USES_MU : 0U) |
					((tier == HNSW_MORPHCACHE_TIER_L2) ? HNSW_MORPHCACHE_FLAG_HAS_L2 : 0U) |
					((f2 & HNSW_MORPHCACHE_F2_HAS_ADJ) ? HNSW_MORPHCACHE_FLAG_HAS_ADJ : 0U));
}

static inline uint8
HnswMorphCacheFrameAdjCount(uint32 fw)
{
	if (((fw >> 21) & HNSW_MORPHCACHE_F2_HAS_ADJ) == 0)
		return 0;
	return (uint8) (((fw >> 15) & 0x3FU) + 1U);
}

static inline bool
HnswMorphCacheFrameIsL2(uint32 fw)
{
	return ((fw >> 25) & 1U) != 0;
}

static inline uint8
HnswMorphCachePackEpoch8(uint32 ep)
{
	if (ep == 0)
		return 0;
	return (uint8) (((ep - 1U) % 255U) + 1U);
}

static inline uint32
HnswMorphCachePackNbMeta(OffsetNumber offno, uint8 level, uint8 version, uint8 ep8)
{
	return ((uint32) offno & 0xFFFU) |
		(((uint32) level & 0x0FU) << 12) |
		((uint32) version << 16) |
		((uint32) ep8 << 24);
}

static inline OffsetNumber
HnswMorphCacheNbMetaOffno(uint32 nm)
{
	return (OffsetNumber) (nm & 0xFFFU);
}

static inline uint8
HnswMorphCacheNbMetaLevel(uint32 nm)
{
	return (uint8) ((nm >> 12) & 0x0FU);
}

static inline uint8
HnswMorphCacheNbMetaVersion(uint32 nm)
{
	return (uint8) ((nm >> 16) & 0xFFU);
}

static inline uint8
HnswMorphCacheNbMetaEpoch8(uint32 nm)
{
	return (uint8) ((nm >> 24) & 0xFFU);
}

static inline uint16
HnswMorphCacheFloatToBf16(float f)
{
	uint32		u;

	memcpy(&u, &f, sizeof(uint32));
	/* Round to nearest even bfloat16 */
	u += 0x7FFFU + ((u >> 16) & 1U);
	return (uint16) (u >> 16);
}

static inline float
HnswMorphCacheBf16ToFloat(uint16 b)
{
	uint32		u = (uint32) b << 16;
	float		f;

	memcpy(&f, &u, sizeof(float));
	return f;
}

static inline uint32
HnswMorphCacheExtraScalarBytesFromFrame(uint32 fw, uint16 dim)
{
	(void) dim;
	/* L2 always stores inline dot_x_mu so qp->q_uses_mu works even when x_uses_mu==false */
	return HnswMorphCacheFrameIsL2(fw) ? 4U : 0U;
}

static inline uint32
HnswMorphCacheTopBytesFromFrame(uint32 fw, uint16 dim)
{
	(void) dim;
	return HnswSpectralTopBytes(HnswMorphCacheFramePcaBlocks(fw), HnswMorphCacheFrameBlock0I8(fw));
}

static inline uint32
HnswMorphCacheL1SectionBytesFromFrame(uint32 fw, uint16 dim)
{
	uint8		tier = HnswMorphCacheFrameTier(fw);

	return HnswMorphCacheExtraScalarBytesFromFrame(fw, dim) +
		HnswMorphCacheTopBytesFromFrame(fw, dim) +
		HnswMorphCacheTierResBytes((int) dim, tier);
}

static inline uint32
HnswMorphCacheL2SectionBytesFromFrame(uint32 fw, uint16 dim)
{
	if (HnswMorphCacheFrameTier(fw) != HNSW_MORPHCACHE_TIER_L2)
		return 0U;
	return (uint32) sizeof(HnswMorphCacheL2Hdr) + HnswMorphCacheTierResBytes((int) dim, HNSW_MORPHCACHE_TIER_L1);
}

typedef enum HnswCacheLayoutMode
{
	HNSW_CACHE_LAYOUT_UNINIT = 0,
	HNSW_CACHE_LAYOUT_DIST_FILTER = 1,
	HNSW_CACHE_LAYOUT_MORPHCACHE = 2
}			HnswCacheLayoutMode;

/* Per-query counterfactual tier measurements for the stateless noise-vs-gap policy */
typedef struct HnswMorphCacheQueryCostSample
{
	uint32		code_probes;
	float		frontier_gap;
	float		cf_sigma[4];
}			HnswMorphCacheQueryCostSample;

/* Shared-memory EWMA state for the stateless noise-vs-gap precision floor policy */
typedef struct HnswMorphCacheUtilityState
{
	uint64		queries_seen;
	bool		has_code_hit;
	bool		has_adj_hit;
	bool		has_cost_samples;
	double		ewma_code_hit;
	double		ewma_adj_hit;
	double		ewma_code_probes;
	double		ewma_gap;
	double		ewma_cf_sigma[4];
}			HnswMorphCacheUtilityState;

/* Shared-memory control block placed in fixed prefix of "hnsw dist filter cache" */
typedef struct HnswMorphCacheCtrl
{
	pg_atomic_uint32 active_layout;
	pg_atomic_uint32 layout_epoch;
	slock_t		ring_lock;
	slock_t		ctrl_lock;
	uint32		dir_sets;
	uint32		configured_dim;
	pg_atomic_uint32 ewma_code_hit_q16;	/* fixed-point 0..65536 */
	pg_atomic_uint32 ewma_adj_hit_q16;	/* fixed-point 0..65536 */
	pg_atomic_uint32 target_tier;		/* stateless noise-vs-gap floor t_safe */
	pg_atomic_uint32 avg_adj_bytes;		/* EWMA of EF adj section bytes */
	pg_atomic_uint32 ring_wrapped;		/* 0 until head_off >= ring_cap */
	Size		ring_offset;			/* byte offset of ring inside bulk_base */
	uint64		ring_cap;				/* usable ring bytes (multiple of 64) */
	uint64		guard_bytes;			/* safety guard band */
	pg_atomic_uint64 head_off;			/* monotonic write head */
	pg_atomic_uint64 tail_off;			/* monotonic safe-reclaim frontier */
	uint64		sweep_off;				/* tail-sweep CLOCK cursor (under ring_lock) */
	pg_atomic_uint64 queries_completed;
	HnswMorphCacheUtilityState util;
}			HnswMorphCacheCtrl;

typedef struct HnswMorphCacheStats
{
	uint64		queries;
	uint64		code_probes;
	uint64		code_hits;
	uint64		adj_probes;
	uint64		adj_hits;
	uint64		trav_misses;
	uint64		pivot_verified;
	uint64		rerank_verified;
	uint64		l2_evals;
	uint64		l2_promotions;
	uint64		subbit_evals;
	uint64		tier_promotions;
	uint64		rescues;
	uint64		rescue_bytes;
	uint64		demotions;
	uint64		dir_evictions;
	uint64		zero_reencode_reuses;
}			HnswMorphCacheStats;

/* Probe result returned by fast HashDir lookup */
typedef struct HnswMorphCacheDirHit
{
	uint32		set_idx;
	uint8		way;
	bool		found;
	uint64		meta;
}			HnswMorphCacheDirHit;

/* Decoded traversal hit result */
typedef struct HnswMorphCacheEvalOut
{
	float		dist_hat;
	float		sigma;
	BlockNumber neighborPage;
	OffsetNumber neighborOffno;
	uint8		level;
	uint8		version;
	uint8		tier;
	bool		has_adj;
	bool		used_l2;
	bool		stale_epoch;
}			HnswMorphCacheEvalOut;

extern PGDLLIMPORT HnswMorphCacheStats hnsw_morphcache_stats;

extern void HnswMorphCacheInitLayoutLocked(int dim, bool need_zero);

extern uint32 HnswMorphCacheEncodeAdjEF(const uint64 *tids48_in, int count, uint16 nb_gen16,
								  uint8 *out_buf, uint32 out_cap);
extern int	HnswMorphCacheDecodeAdjEF(const uint8 *adj_buf, uint32 adj_avail, int count,
								uint64 *tids48_out, uint16 *nb_gen16_out);

static inline HnswMorphCacheDirSet *
HnswMorphCacheGetDirBase(void)
{
	return (HnswMorphCacheDirSet *) hnsw_dist_filter_bulk_base;
}

static inline uint8 *
HnswMorphCacheGetRingBase(void)
{
	return (uint8 *) (hnsw_dist_filter_bulk_base + hnsw_morphcache_ctrl->ring_offset);
}

static inline uint32
HnswMorphCacheDirSetIdx(uint32 h32, uint32 dir_sets)
{
	return (uint32) (((uint64) h32 * (uint64) dir_sets) >> 32);
}

static inline void
HnswMorphCachePrefetchDirFromHash(uint64 kh)
{
	uint32		nsets = hnsw_morphcache_ctrl->dir_sets;
	HnswMorphCacheDirSet *dir = HnswMorphCacheGetDirBase();
	uint32		s1 = HnswMorphCacheDirSetIdx((uint32) kh, nsets);
	uint32		s2 = HnswMorphCacheDirSetIdx((uint32) (kh >> 32), nsets);

	__builtin_prefetch(&dir[s1].tags[0], 0, 2);
	__builtin_prefetch(&dir[s1].tags[8], 0, 2);
	if (s2 != s1)
	{
		__builtin_prefetch(&dir[s2].tags[0], 0, 2);
		__builtin_prefetch(&dir[s2].tags[8], 0, 2);
	}
}

static inline uint64
HnswMorphCachePhysOff(uint64 ring_off, uint64 ring_cap)
{
	if (likely(ring_off < ring_cap))
		return ring_off;
	if (ring_off < (ring_cap << 1))
		return ring_off - ring_cap;
	return ring_off % ring_cap;
}

static inline void
HnswMorphCachePrefetchRecord(uint64 meta, uint32 max_bytes)
{
	uint64		ring_off = HnswMorphCacheMetaOff(meta);
	uint32		rec_bytes = HnswMorphCacheMetaRecBytes(meta);
	uint64		ring_cap = hnsw_morphcache_ctrl->ring_cap;
	uint64		phys = HnswMorphCachePhysOff(ring_off, ring_cap);
	uint32		pref_len = Min(rec_bytes, max_bytes);

	if (likely(phys + rec_bytes <= ring_cap))
	{
		const uint8 *p = HnswMorphCacheGetRingBase() + phys;

		for (uint32 off = 0; off < pref_len; off += 64)
			__builtin_prefetch(p + off, 0, 2);
	}
}

/* Accepted hit returned by batched MorphCache evaluator */
typedef struct HnswMorphCacheBatchAccept
{
	uint8		idx;
	HnswMorphCacheEvalOut ev;
}			HnswMorphCacheBatchAccept;

#ifdef HNSW_DIST_FILTER_CAN_AVX2
HNSW_DIST_FILTER_TARGET_AVX2
static inline int
HnswMorphCacheMatchSet16Avx2(const uint64 *tags, __m256i vt)
{
	__m256i		v0 = _mm256_loadu_si256((const __m256i *) (tags + 0));
	__m256i		v1 = _mm256_loadu_si256((const __m256i *) (tags + 4));
	int			m0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v0, vt)));
	int			m1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v1, vt)));
	int			m_lo = m0 | (m1 << 4);
	__m256i		v2;
	__m256i		v3;
	int			m2;
	int			m3;
	int			m_hi;

	if (m_lo != 0)
		return __builtin_ctz((unsigned int) m_lo);

	v2 = _mm256_loadu_si256((const __m256i *) (tags + 8));
	v3 = _mm256_loadu_si256((const __m256i *) (tags + 12));
	m2 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v2, vt)));
	m3 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v3, vt)));
	m_hi = m2 | (m3 << 4);
	if (m_hi != 0)
		return 8 + __builtin_ctz((unsigned int) m_hi);
	return -1;
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline bool
HnswMorphCacheProbeDirAvx2(uint64 kh, HnswMorphCacheDirHit *hit_out)
{
	uint32		nsets = hnsw_morphcache_ctrl->dir_sets;
	HnswMorphCacheDirSet *dir = HnswMorphCacheGetDirBase();
	uint64		tag = kh | UINT64CONST(1);
	uint32		s1 = HnswMorphCacheDirSetIdx((uint32) kh, nsets);
	uint32		s2;
	__m256i		vt = _mm256_set1_epi64x((long long) tag);
	int			w;

	w = HnswMorphCacheMatchSet16Avx2(dir[s1].tags, vt);
	if (w >= 0)
	{
		uint64		meta = pg_atomic_read_u64(&dir[s1].meta[w]);

		if (likely(meta != 0))
		{
			hit_out->set_idx = s1;
			hit_out->way = (uint8) w;
			hit_out->meta = meta;
			hit_out->found = true;
			return true;
		}
	}

	s2 = HnswMorphCacheDirSetIdx((uint32) (kh >> 32), nsets);
	if (s2 != s1)
	{
		w = HnswMorphCacheMatchSet16Avx2(dir[s2].tags, vt);
		if (w >= 0)
		{
			uint64		meta = pg_atomic_read_u64(&dir[s2].meta[w]);

			if (likely(meta != 0))
			{
				hit_out->set_idx = s2;
				hit_out->way = (uint8) w;
				hit_out->meta = meta;
				hit_out->found = true;
				return true;
			}
		}
	}

	hit_out->found = false;
	return false;
}
#endif

static inline bool
HnswMorphCacheProbeDir(uint64 kh, HnswMorphCacheDirHit *hit_out)
{
#ifdef HNSW_DIST_FILTER_CAN_AVX2
	if (likely(hnsw_dist_filter_cpu_ok))
		return HnswMorphCacheProbeDirAvx2(kh, hit_out);
#endif
	hit_out->found = false;
	return false;
}

static inline void
HnswMorphCacheMarkDirHit(uint32 set_idx, uint8 way, uint64 cur_meta, bool mark_popped)
{
	uint8		hits = HnswMorphCacheMetaHits(cur_meta);
	bool		popped = HnswMorphCacheMetaPopped(cur_meta);
	uint8		new_hits;
	bool		new_popped;
	uint64		new_meta;

	/*
	 * Saturate at 3 hits (plus popped bit) so hot hubs incur zero atomic RMW
	 * traffic in the steady state while still encoding full CLOCK priority.
	 */
	if (likely(hits >= 3 && (!mark_popped || popped)))
		return;

	new_hits = (hits < 3) ? (uint8) (hits + 1U) : hits;
	new_popped = popped || mark_popped;
	new_meta = (cur_meta & ~(HNSW_MORPHCACHE_META_HITS_MASK << HNSW_MORPHCACHE_META_HITS_SHIFT)) |
		(((uint64) new_hits) << HNSW_MORPHCACHE_META_HITS_SHIFT) |
		(new_popped ? HNSW_MORPHCACHE_META_POPPED : UINT64CONST(0));

	if (new_meta != cur_meta)
	{
		HnswMorphCacheDirSet *dir = HnswMorphCacheGetDirBase();

		(void) pg_atomic_compare_exchange_u64(&dir[set_idx].meta[way], &cur_meta, new_meta);
	}
}

extern bool HnswMorphCacheLookupEval(HnswDistFilterQuery *sq,
							   const HnswMorphCacheDirHit *dir_hit,
							   BlockNumber blkno, OffsetNumber offno,
							   float cutoff_dist, bool have_cutoff,
							   HnswMorphCacheEvalOut *out);

extern void HnswMorphCacheEvalHitBatch(HnswDistFilterQuery *sq,
								 const BlockNumber *blknos,
								 const OffsetNumber *offnos,
								 const HnswMorphCacheDirHit *dir_hits,
								 const uint8 *hit_idxs,
								 int n_hits,
								 float cutoff_dist,
								 bool have_cutoff,
								 bool mark_hits,
								 HnswMorphCacheBatchAccept *acc_out,
								 int *n_acc_out,
								 uint8 *late_idxs_out,
								 int *n_late_out,
								 uint32 *code_hits_out,
								 uint32 *l2_evals_out,
								 uint32 *subbit_evals_out);

/*
 * Try to load compressed layer-0 neighbor TIDs from MorphCache on pop.
 * Returns:
 *   1 = Adj HIT (tids48_out[0..*n_tids_out-1] populated and nb_gen validated)
 *   0 = Code HIT (valid code record copied into code_copy_out of size *code_copy_bytes_out,
 *       so caller can append compressed Adj after reading neighborPage without re-encoding)
 *  -1 = Complete MISS
 */
extern int	HnswMorphCacheLookupAdjOnPop(const HnswDistFilterQuery *sq,
								   BlockNumber blkno, OffsetNumber offno,
								   bool mark_hits,
								   uint64 *tids48_out, int *n_tids_out,
								   uint8 *code_copy_out, uint32 *code_copy_bytes_out,
								   HnswMorphCacheDirHit *dir_hit_out);

extern void HnswMorphCacheAdmitVector(const HnswDistFilterQuery *sq,
								BlockNumber blkno, OffsetNumber offno,
								uint8 level, uint8 version,
								BlockNumber neighborPage, OffsetNumber neighborOffno,
								const void *x_vec_raw,
								void *opt_entry, uint64 opt_ver, bool opt_validate,
								const uint64 *adj_tids48, int adj_count,
								uint32 nb_gen32, bool has_adj,
								uint8 target_tier, bool mark_popped,
								bool observe_reservoir);

extern void HnswMorphCacheUpgradeAdjFromCopy(const HnswDistFilterQuery *sq,
									   const uint8 *code_copy, uint32 code_copy_bytes,
									   const uint64 *adj_tids48, int adj_count,
									   uint32 nb_gen32);

extern void HnswMorphCacheUpgradeTier(const HnswDistFilterQuery *sq,
								BlockNumber blkno, OffsetNumber offno,
								uint8 level, uint8 version,
								BlockNumber neighborPage, OffsetNumber neighborOffno,
								const void *x_vec_raw,
								void *opt_entry, uint64 opt_ver, bool opt_validate,
								uint8 target_tier);

extern void HnswMorphCacheObserveAdjBytes(uint32 adj_section_bytes);

extern void HnswMorphCacheRecordQueryOutcome(int dim,
									   uint32 code_probes, uint32 code_hits,
									   uint32 adj_probes, uint32 adj_hits,
									   const HnswMorphCacheQueryCostSample *cost);

extern void HnswMorphCacheRecordQueryHitRate(uint32 code_probes, uint32 code_hits);

#endif							/* HNSWMORPHCACHE_H */
