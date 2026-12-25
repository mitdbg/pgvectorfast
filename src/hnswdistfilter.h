/*
 * Lockless blk_gen + Calico-validated Dimension-Inverse Two-Tier Split Bit-Plane
 * [Tier L1: Base (b3+b2 for <=2048d, b3 for >2048d) | Tier L2: On-Uncertainty Refinement (lo2 for <=2048d, b2 for >2048d)]
 * RaBitQ distance filter cache (256d..4096d, vector & halfvec, in-memory & OOM adaptive).
 */
#ifndef HNSWDISTFILTER_H
#define HNSWDISTFILTER_H

#include "postgres.h"
#include <math.h>
#include "port/atomics.h"
#include "storage/block.h"
#include "storage/off.h"
#include "storage/relfilelocator.h"
#include "halfutils.h"
#include "halfvec.h"
#include "vector.h"

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#define HNSW_DIST_FILTER_CAN_AVX2 1
#define HNSW_DIST_FILTER_TARGET_AVX2 __attribute__((target("avx2,fma,f16c")))
#define HNSW_DIST_FILTER_TARGET_VNNI __attribute__((target("avx2,fma,f16c,avxvnni")))
#else
#define HNSW_DIST_FILTER_TARGET_AVX2
#define HNSW_DIST_FILTER_TARGET_VNNI
#endif

#define HNSW_DIST_FILTER_MIN_DIM		256
#define HNSW_DIST_FILTER_MAX_CHUNKS		32
#define HNSW_DIST_FILTER_MAX_CHUNKS1	((HNSW_DIST_FILTER_MAX_CHUNKS + 1) >> 1)	/* 16 */
#define HNSW_DIST_FILTER_MAX_DIM		(HNSW_DIST_FILTER_MAX_CHUNKS * 128)			/* 4096 */
#define HNSW_DIST_FILTER_BIT_BYTES		(HNSW_DIST_FILTER_MAX_DIM / 8)				/* 512 */
#define HNSW_DIST_FILTER_STAGE_BYTES	(HNSW_DIST_FILTER_MAX_DIM / 4)				/* 1024 */
#define HNSW_DIST_FILTER_GROUP_LINES	104U
#define HNSW_DIST_FILTER_WAYS			24
#define HNSW_DIST_FILTER_SIGMA_K		2.0f
#define HNSW_DIST_FILTER_BLKGEN_BUCKETS	4096U
#define HNSW_DIST_FILTER_BLKGEN_MASK	(HNSW_DIST_FILTER_BLKGEN_BUCKETS - 1U)
#define HNSW_DIST_FILTER_L2_FLAG		0x8000U
#define HNSW_DIST_FILTER_TIER_MASK		0xE000U
#define HNSW_MORPHCACHE_MAX_TIERS_LIMIT	4
#define HNSW_SPECTRAL_BLOCK_DIMS		32
#define HNSW_SPECTRAL_BLOCK_I4_BYTES	18	/* 2B fp16 scale + 16B split-half nibbles */
#define HNSW_SPECTRAL_BLOCK_I8_BYTES	34	/* 2B fp16 scale + 32B signed int8 */
#define HNSW_SPECTRAL_MAX_BLOCKS		5
#define HNSW_SPECTRAL_RANK				(HNSW_SPECTRAL_MAX_BLOCKS * HNSW_SPECTRAL_BLOCK_DIMS)	/* 160 */
#define HNSW_SPECTRAL_MAX_TOP_BYTES		(HNSW_SPECTRAL_BLOCK_I8_BYTES + (HNSW_SPECTRAL_MAX_BLOCKS - 1) * HNSW_SPECTRAL_BLOCK_I4_BYTES)	/* 106 */
#define HNSW_SPECTRAL_RESERVOIR_CAP		512

static inline int
HnswSpectralMaxFitRank(int dim, int num_samples)
{
	int			r = HNSW_SPECTRAL_RANK;

	if (dim / 2 < r)
		r = dim / 2;
	if (num_samples / 2 < r)
		r = num_samples / 2;
	return r & ~31;
}

static inline uint32
HnswSpectralTopBytes(uint8 num_blocks, bool block0_i8)
{
	if (num_blocks == 0)
		return 0U;
	return block0_i8
		? (uint32) (HNSW_SPECTRAL_BLOCK_I8_BYTES + (uint32) (num_blocks - 1U) * HNSW_SPECTRAL_BLOCK_I4_BYTES)
		: ((uint32) num_blocks * (uint32) HNSW_SPECTRAL_BLOCK_I4_BYTES);
}

static inline int
HnswSpectralActiveRank(int dim)
{
	return (dim <= 384) ? 32 : 64;
}

static inline int
HnswMorphCacheTopPayloadBytes(int dim)
{
	return (dim <= 384) ? HNSW_SPECTRAL_BLOCK_I4_BYTES : (HNSW_SPECTRAL_BLOCK_I4_BYTES * 2);
}
#define HNSW_SPECTRAL_MAX_EPOCHS		4
#define HNSW_SPECTRAL_MAX_RELS			4

#define HNSW_SPECTRAL_FLAG_R_ACTIVE		0x01U
#define HNSW_SPECTRAL_FLAG_USES_MU		0x02U
#define HNSW_SPECTRAL_FLAG_RES_1B		0x04U
#define HNSW_MORPHCACHE_FLAG_HAS_L2			0x10U
#define HNSW_MORPHCACHE_FLAG_HAS_ADJ			0x20U

/* Extra readable zero-filled guard page past ring_base + ring_cap for SIMD over-reads */
#define HNSW_MORPHCACHE_TAIL_GUARD_BYTES		4096U

/* 4-tier Adaptive Precision Tiering for MorphCache residual bitplanes */
#define HNSW_MORPHCACHE_TIER_Q25				0U	/* 0.25-bit/dim prefix (padded >= 768) */
#define HNSW_MORPHCACHE_TIER_Q50				1U	/* 0.50-bit/dim prefix (padded >= 512) */
#define HNSW_MORPHCACHE_TIER_L1				2U	/* 1.00-bit/dim full rotated residual */
#define HNSW_MORPHCACHE_TIER_L2				3U	/* 2.00-bit/dim (L1 + 2nd bitplane) */

static inline uint32
HnswMorphCacheTierResBytes(int dim, uint8 tier)
{
	uint32		padded = (((uint32) dim + 127U) >> 7) << 7;
	uint32		l1_bytes = padded >> 3;

	if (tier >= HNSW_MORPHCACHE_TIER_L1 || padded < 512U)
		return l1_bytes;
	if (tier == HNSW_MORPHCACHE_TIER_Q50 || padded < 768U)
		return l1_bytes >> 1;
	return l1_bytes >> 2;
}

static inline uint8
HnswMorphCacheMinTier(int dim)
{
	uint32		padded = (((uint32) dim + 127U) >> 7) << 7;

	if (padded >= 768U)
		return HNSW_MORPHCACHE_TIER_Q25;
	if (padded >= 512U)
		return HNSW_MORPHCACHE_TIER_Q50;
	return HNSW_MORPHCACHE_TIER_L1;
}

static inline uint8
HnswMorphCacheClampTier(int dim, uint8 tier)
{
	uint32		padded = (((uint32) dim + 127U) >> 7) << 7;

	if (tier >= HNSW_MORPHCACHE_TIER_L2)
		return HNSW_MORPHCACHE_TIER_L2;
	if (tier == HNSW_MORPHCACHE_TIER_L1 || padded < 512U)
		return HNSW_MORPHCACHE_TIER_L1;
	if (tier == HNSW_MORPHCACHE_TIER_Q50 || padded < 768U)
		return HNSW_MORPHCACHE_TIER_Q50;
	return HNSW_MORPHCACHE_TIER_Q25;
}

typedef struct HnswMorphCacheL2Hdr
{
	float		scale_l2;
	float		err_coef_l2;
}			HnswMorphCacheL2Hdr;

struct HnswMorphCacheCtrl;

typedef enum HnswDistFilterMode
{
	HNSW_DF_MODE_BITPLANE = 0,
	HNSW_DF_MODE_RABITQ_1B = 1,
	HNSW_DF_MODE_RABITQ_SSD = 2,
	HNSW_DF_MODE_EXRABITQ_2B = 3,
	HNSW_DF_MODE_EXRABITQ_4B = 4,
	HNSW_DF_MODE_MORPHCACHE = 5
}			HnswDistFilterMode;

typedef struct HnswDistFilterBucketTags
{
	uint64		fp[HNSW_DIST_FILTER_WAYS];	/* 24 * 8B = 192B (3 cache lines) */
}			HnswDistFilterBucketTags;

typedef struct HnswDistFilterArenaLine
{
	uint8		bytes[64];
}			HnswDistFilterArenaLine;

typedef struct HnswDistFilterSlotHeader
{
	pg_atomic_uint64 seq;		/* even = valid, odd = update in progress (8B) */
	Oid			dbOid;			/* 4B */
	RelFileNumber relNode;		/* 4B */
	BlockNumber blkno;			/* 4B */
	OffsetNumber offno;			/* 2B */
	uint16		dim;			/* 2B: bit 15 = is_l2_tier, bits 0..14 = dim */
	uint64		blk_gen;		/* 8B: (write_seq << 16) | 0 */
	float		half_norm2_x;	/* 4B (0.5 * ||x||^2) */
	float		inv_norm2_x;	/* 4B */
	union
	{
		struct
		{
			float		scale_x;		/* 4B */
			float		err_coef_x;		/* 4B */
			float		scale_hi;		/* 4B */
			float		err_coef_hi;	/* 4B */
			float		scale_b3;		/* 4B */
			float		err_coef_b3;	/* 4B */
		};
		struct
		{
			float		scale_res;		/* 4B */
			float		err_coef_res;	/* 4B */
			float		scale_top;		/* 4B */
			float		dot_x_mu;		/* 4B */
			float		norm2_res;		/* 4B */
			uint16		basis_epoch;	/* 2B */
			uint8		flags;			/* 1B */
			uint8		mode_tag;		/* 1B */
		}			sp;
	};							/* 24B -> total header = 64B (line 0) */
}			HnswDistFilterSlotHeader;

typedef struct HnswDistFilterSlot
{
	HnswDistFilterSlotHeader hdr;
	uint8		payload[FLEXIBLE_ARRAY_MEMBER];
}			HnswDistFilterSlot;

typedef struct HnswSpectralQueryEpoch
{
	uint32		epoch;
	bool		valid;
	bool		r_active;
	bool		q_uses_mu;
	bool		res_1b;
	uint8		num_pca_blocks;
	bool		block0_i8;
	uint16		res_nchunks1;
	uint16		half_chunks1;
	uint16		prog_chunks1;
	float		prog_scale_mult;
	float		q_dot_mu;
	float		norm2_mu;
	float		q_top_ks2_norm2;
	float		q_top_head_norm2;
	float		q_top_tail_norm2;
	float		sum_q_top_blocks[HNSW_SPECTRAL_MAX_BLOCKS];
	float		q_top_blk_norm2[HNSW_SPECTRAL_MAX_BLOCKS];
	float		q_scale_res;
	float		q_res_norm2;
	float		q_res_ks2_norm2;
	int32		C_q;
	int32		C_q_05;
	int32		C_q_prog;
	int32		C_q_tier[4];
	float		q_top_f32[HNSW_SPECTRAL_RANK];
	int8		q_res_i8[HNSW_DIST_FILTER_MAX_DIM];
}			HnswSpectralQueryEpoch;

struct HnswDistFilterQuery;
struct HnswDistFilterStage1State;

typedef struct HnswDistFilterOps
{
	HnswDistFilterMode mode;
	const char *name;
	void		(*prepare_query) (struct HnswDistFilterQuery *sq, const float *q_src);
	bool		(*encode_slot) (const struct HnswDistFilterQuery *sq, const float *x_src,
								float norm2, HnswDistFilterSlot *slot, uint8 tier);
	void		(*prefetch_payload) (const struct HnswDistFilterQuery *sq, int32 slot_idx);
	int			(*eval_cand) (struct HnswDistFilterQuery *sq, int32 slot_idx,
							  BlockNumber blkno, OffsetNumber offno,
							  float half_q_minus_max,
							  struct HnswDistFilterStage1State *st);
	int			(*eval_tier) (struct HnswDistFilterQuery *sq,
							  struct HnswDistFilterStage1State *st,
							  uint8 tier,
							  float half_q_minus_max);
}			HnswDistFilterOps;

typedef struct HnswDistFilterQuery
{
	bool		active;
	bool		is_l2;
	bool		is_halfvec;
	bool		is_ring;
	bool		l1_has_b2;		/* true for dim <= 2048 (L1=b3+b2, L2=lo2); false for dim > 2048 (L1=b3, L2=b2) */
	bool		l1_has_lo2;		/* true for dim <= 512 (direct 4-bit b3+b2+lo2 in L1, no L2 needed) */
	uint8		slot_lines;		/* identical 64B-line stride for both L1 and L2 slots of this dim */
	uint8		group_ways;
	uint8		b1_lines;
	uint8		lo2_lines;
	uint8		sp_max_tiers;
	uint8		way_mask0;
	uint8		way_mask1;
	uint8		way_mask2;
	HnswDistFilterMode filter_mode;
	const HnswDistFilterOps *ops;
	uint16		dim;
	uint16		nchunks;
	uint16		nchunks1;
	uint16		b1_bytes;
	uint16		lo2_bytes;
	uint16		sub_dim;		/* active rotated coordinates for rabitq / rabitq_ssd */
	uint16		res_nchunks1;	/* 256-bit chunks in single-stage / residual payload */
	uint16		res_bytes;		/* payload bytes for single-stage / residual band */
	uint32		mode_stamp;
	Oid			dbOid;
	RelFileNumber relNode;
	uint64		rel_hash;
	float		norm2_q;
	float		inv_norm2_q;
	float		q_scale;
	int32		C_q;
	int32		six_C_q;
	float		ks;
	float		ks2;
	float		ks2_norm2_q;
	int8		q_i8[HNSW_DIST_FILTER_MAX_DIM];
	float		q_raw[HNSW_DIST_FILTER_MAX_DIM];
	uint32		sp_curr_epoch;
	HnswSpectralQueryEpoch sp_epochs[HNSW_SPECTRAL_MAX_EPOCHS];
}			HnswDistFilterQuery;

typedef struct HnswDistFilterStats
{
	uint64		queries;
	uint64		candidates;
	uint64		cache_hits;
	uint64		pruned_b3;
	uint64		pruned_b2;
	uint64		pruned_lo2;
	uint64		strong_accept;
	uint64		full_verified;
}			HnswDistFilterStats;

extern PGDLLIMPORT bool hnsw_enable_dist_filter;
extern PGDLLIMPORT bool hnsw_enable_morphcache;
extern PGDLLIMPORT int hnsw_dist_filter_mode;
extern PGDLLIMPORT int hnsw_morphcache_max_tiers;
extern PGDLLIMPORT int hnsw_morph_cache_size;
extern PGDLLIMPORT bool hnsw_dist_filter_cpu_ok;
extern PGDLLIMPORT bool hnsw_dist_filter_cpu_vnni;
extern PGDLLIMPORT HnswDistFilterBucketTags *hnsw_dist_filter_tags;
extern PGDLLIMPORT HnswDistFilterArenaLine *hnsw_dist_filter_arena;
extern PGDLLIMPORT pg_atomic_uint64 *hnsw_dist_filter_blk_gen;
extern PGDLLIMPORT pg_atomic_uint32 *hnsw_dist_filter_clock;
extern PGDLLIMPORT pg_atomic_uint32 *hnsw_dist_filter_group_mode;
extern PGDLLIMPORT uint32 hnsw_dist_filter_buckets;
extern PGDLLIMPORT char *hnsw_dist_filter_bulk_base;
extern PGDLLIMPORT Size hnsw_dist_filter_bulk_bytes;
extern PGDLLIMPORT struct HnswMorphCacheCtrl *hnsw_morphcache_ctrl;
extern PGDLLIMPORT HnswDistFilterStats hnsw_dist_filter_stats;

extern Size HnswDistFilterShmemSize(void);
extern void HnswDistFilterShmemRequest(void);
extern void HnswDistFilterShmemStartup(void);

extern bool HnswDistFilterAcquireLayout(bool want_morphcache, int dim);
extern void HnswDistFilterReleaseLayout(void);

extern void HnswSpectralPrepareQueryForRing(HnswDistFilterQuery *sq,
											Oid dbOid, RelFileNumber relNode,
											bool is_l2, bool is_halfvec,
											const Vector *queryVec);

extern bool HnswSpectralEncodeMorphCacheL1L2(const HnswDistFilterQuery *sq,
									   const void *x_vec_raw,
									   void *opt_entry, uint64 opt_ver, bool opt_validate,
									   BlockNumber blkno, uint64 expected_blk_gen,
									   uint8 target_tier, bool observe_reservoir,
									   float *half_norm2_out,
									   float *scale_res_out,
									   float *dot_x_mu_out,
									   float *norm2_res_out,
									   uint16 *basis_epoch_out,
									   uint8 *sp_flags_out,
									   uint8 *num_pca_blocks_out,
									   bool *block0_i8_out,
									   uint8 *l1_out, int *l1_bytes_out,
									   HnswMorphCacheL2Hdr *l2_hdr_out,
									   uint8 *l2_plane_out, int *l2_bytes_out);

typedef struct HnswMorphCacheL1State
{
	const HnswSpectralQueryEpoch *qp;
	float		mu_plus_top;
	float		var_dot_top;
	float		half_norm2_x;
	float		norm2_res;
	int32		dot_b1;
}			HnswMorphCacheL1State;

extern bool HnswSpectralResolveEpoch8(Oid dbOid, RelFileNumber relNode,
									  uint16 dim, uint32 curr_epoch,
									  uint8 ep8, uint16 *epoch_out);

extern bool HnswSpectralEvalMorphCacheL1(HnswDistFilterQuery *sq,
								   uint16 basis_epoch, uint8 sp_flags,
								   uint8 tier,
								   uint8 num_pca_blocks, bool block0_i8,
								   float half_norm2_x,
								   float scale_res,
								   float dot_x_mu, float norm2_res,
								   const uint8 *l1_payload,
								   HnswMorphCacheL1State *st_out,
								   float *dist_hat_out, float *sigma_out);

extern void HnswSpectralEvalMorphCacheL2(const HnswDistFilterQuery *sq,
								   const HnswMorphCacheL1State *st,
								   const HnswMorphCacheL2Hdr *l2_hdr,
								   const uint8 *l2_plane,
								   float *dist_hat_out, float *sigma_out);

extern void HnswDistFilterPrepareQuery(HnswDistFilterQuery *sq,
									   Oid dbOid, RelFileNumber relNode,
									   bool is_l2, bool is_halfvec,
									   const Vector *queryVec);

extern void HnswDistFilterInsert(const HnswDistFilterQuery *sq,
								 BlockNumber blkno, OffsetNumber offno,
								 void *entry_ptr, uint64 opt_ver,
								 uint8 tier,
								 const void *x_vec);

extern void HnswDistFilterInsertPinned(const HnswDistFilterQuery *sq,
									   BlockNumber blkno, OffsetNumber offno,
									   uint8 tier,
									   const void *x_vec);

extern const HnswDistFilterOps *HnswDistFilterOpsGet(HnswDistFilterMode mode);

static inline uint64
hnsw_dist_filter_mix64(uint64 x)
{
	x ^= x >> 30;
	x *= UINT64CONST(0xbf58476d1ce4e5b9);
	x ^= x >> 27;
	x *= UINT64CONST(0x94d049bb133111eb);
	x ^= x >> 31;
	return x;
}

static inline uint64
HnswDistFilterRelHash(Oid dbOid, RelFileNumber relNode)
{
	return hnsw_dist_filter_mix64(((uint64) dbOid << 32) | (uint64) relNode);
}

static inline uint64
HnswDistFilterKeyHashFromTid48(uint64 rel_hash, uint64 tid48)
{
	return hnsw_dist_filter_mix64(tid48 ^ rel_hash);
}

static inline uint64
HnswDistFilterL2HashFromL1(uint64 kh_l1)
{
	return hnsw_dist_filter_mix64(kh_l1 ^ UINT64CONST(0xA5A5A5A55A5A5A5A));
}

static inline uint64
HnswDistFilterTierHashFromL1(uint64 kh_l1, uint8 tier)
{
	switch (tier)
	{
		case 0:
			return kh_l1;
		case 1:
			return HnswDistFilterL2HashFromL1(kh_l1);
		case 2:
			return hnsw_dist_filter_mix64(kh_l1 ^ UINT64CONST(0x3C3C3C3CC3C3C3C3));
		default:
			return hnsw_dist_filter_mix64(kh_l1 ^ UINT64CONST(0x6969696996969696));
	}
}

static inline uint16
HnswDistFilterTierFlag(uint8 tier)
{
	switch (tier)
	{
		case 0:
			return 0U;
		case 1:
			return HNSW_DIST_FILTER_L2_FLAG;
		case 2:
			return 0x4000U;
		default:
			return 0xC000U;
	}
}

static inline uint64
HnswDistFilterKeyHash(Oid dbOid, RelFileNumber relNode,
					  BlockNumber blkno, OffsetNumber offno)
{
	uint64		tid48 = ((uint64) blkno << 16) | (uint64) offno;

	return HnswDistFilterKeyHashFromTid48(HnswDistFilterRelHash(dbOid, relNode), tid48);
}

static inline uint64
HnswDistFilterTag64FromHash(uint64 h, uint64 blk_gen)
{
	if (likely(blk_gen == 0))
		return h | 1ULL;
	return hnsw_dist_filter_mix64(h ^ (blk_gen * UINT64CONST(0x517cc1b727220a95))) | 1ULL;
}

static inline uint32
HnswDistFilterBlkGenIdx(uint64 rel_hash, BlockNumber blkno)
{
	return (uint32) hnsw_dist_filter_mix64(rel_hash ^ (uint64) blkno) & HNSW_DIST_FILTER_BLKGEN_MASK;
}

static inline uint64
HnswDistFilterReadBlkGen(uint64 rel_hash, BlockNumber blkno)
{
	return pg_atomic_read_u64(&hnsw_dist_filter_blk_gen[HnswDistFilterBlkGenIdx(rel_hash, blkno)]);
}

static inline void
HnswDistFilterBlkGenBegin(Oid dbOid, RelFileNumber relNode, BlockNumber blkno)
{
	if (unlikely(hnsw_dist_filter_blk_gen != NULL))
	{
		uint32		idx = HnswDistFilterBlkGenIdx(HnswDistFilterRelHash(dbOid, relNode), blkno);

		(void) pg_atomic_fetch_add_u64(&hnsw_dist_filter_blk_gen[idx], UINT64CONST(0x10001));
	}
}

static inline void
HnswDistFilterBlkGenEnd(Oid dbOid, RelFileNumber relNode, BlockNumber blkno)
{
	if (unlikely(hnsw_dist_filter_blk_gen != NULL))
	{
		uint32		idx = HnswDistFilterBlkGenIdx(HnswDistFilterRelHash(dbOid, relNode), blkno);

		(void) pg_atomic_fetch_add_u64(&hnsw_dist_filter_blk_gen[idx], UINT64CONST(0x0FFFF));
	}
}

static inline uint32
HnswDistFilterBucketIdx(uint32 h32, uint32 buckets)
{
	return (uint32) (((uint64) h32 * (uint64) buckets) >> 32);
}

static inline HnswDistFilterSlot *
HnswDistFilterGetSlot(const HnswDistFilterQuery *sq, int32 slot_idx)
{
	uint32		b = (uint32) slot_idx >> 5;
	uint32		w = (uint32) slot_idx & 31U;
	Size		line_off = (Size) b * HNSW_DIST_FILTER_GROUP_LINES +
		(Size) w * (Size) sq->slot_lines;

	return (HnswDistFilterSlot *) &hnsw_dist_filter_arena[line_off];
}

static inline void
HnswDistFilterPrefetchTagsFromHash(uint64 h)
{
	uint32		nb = hnsw_dist_filter_buckets;

	__builtin_prefetch(&hnsw_dist_filter_tags[HnswDistFilterBucketIdx((uint32) h, nb)], 0, 2);
	__builtin_prefetch(&hnsw_dist_filter_tags[HnswDistFilterBucketIdx((uint32) (h >> 32), nb)], 0, 2);
}

#ifdef HNSW_DIST_FILTER_CAN_AVX2
HNSW_DIST_FILTER_TARGET_AVX2
static inline int
HnswDistFilterMatchBucketAvx2(const HnswDistFilterQuery *sq, const uint64 *fp, __m256i vt)
{
	__m256i		lo = _mm256_loadu_si256((const __m256i *) fp);
	__m256i		hi = _mm256_loadu_si256((const __m256i *) (fp + 4));
	int			m0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(lo, vt)));
	int			m1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(hi, vt)));
	int			m = (m0 | (m1 << 4)) & (int) sq->way_mask0;

	if (m != 0)
		return __builtin_ctz((unsigned int) m);

	if (sq->way_mask1 != 0)
	{
		lo = _mm256_loadu_si256((const __m256i *) (fp + 8));
		hi = _mm256_loadu_si256((const __m256i *) (fp + 12));
		m0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(lo, vt)));
		m1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(hi, vt)));
		m = (m0 | (m1 << 4)) & (int) sq->way_mask1;
		if (m != 0)
			return 8 + __builtin_ctz((unsigned int) m);

		if (sq->way_mask2 != 0)
		{
			lo = _mm256_loadu_si256((const __m256i *) (fp + 16));
			hi = _mm256_loadu_si256((const __m256i *) (fp + 20));
			m0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(lo, vt)));
			m1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(hi, vt)));
			m = (m0 | (m1 << 4)) & (int) sq->way_mask2;
			if (m != 0)
				return 16 + __builtin_ctz((unsigned int) m);
		}
	}
	return -1;
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline int32
HnswDistFilterLookupFromHashAvx2(const HnswDistFilterQuery *sq, uint64 h, uint64 tag)
{
	uint32		nb = hnsw_dist_filter_buckets;
	uint32		b1 = HnswDistFilterBucketIdx((uint32) h, nb);
	__m256i		vt = _mm256_set1_epi64x((long long) tag);
	uint32		b2;

	if (likely(pg_atomic_read_u32(&hnsw_dist_filter_group_mode[b1]) == sq->mode_stamp))
	{
		int			w = HnswDistFilterMatchBucketAvx2(sq, hnsw_dist_filter_tags[b1].fp, vt);

		if (w >= 0)
			return (int32) ((b1 << 5) | (uint32) w);
	}

	b2 = HnswDistFilterBucketIdx((uint32) (h >> 32), nb);
	if (b2 == b1)
		return -1;
	if (likely(pg_atomic_read_u32(&hnsw_dist_filter_group_mode[b2]) == sq->mode_stamp))
	{
		int			w = HnswDistFilterMatchBucketAvx2(sq, hnsw_dist_filter_tags[b2].fp, vt);

		if (w >= 0)
			return (int32) ((b2 << 5) | (uint32) w);
	}
	return -1;
}
#endif

static inline bool
HnswDistFilterCheckAndMarkRef(int32 slot_idx)
{
	uint32		b = (uint32) slot_idx >> 5;
	uint32		bit = 1U << ((uint32) slot_idx & 31U);
	uint32		cur = pg_atomic_read_u32(&hnsw_dist_filter_clock[b]);

	if ((cur & bit) != 0)
		return true;
	(void) pg_atomic_fetch_or_u32(&hnsw_dist_filter_clock[b], bit);
	return false;
}

static inline void
HnswDistFilterMarkRef(int32 slot_idx)
{
	(void) HnswDistFilterCheckAndMarkRef(slot_idx);
}

static inline void
HnswDistFilterPrefetchSlotHeader(const HnswDistFilterQuery *sq, int32 slot_idx)
{
	__builtin_prefetch(HnswDistFilterGetSlot(sq, slot_idx), 0, 2);
}

static inline void
HnswDistFilterPrefetchSlotB3(const HnswDistFilterQuery *sq, int32 slot_idx)
{
	const char *p = (const char *) HnswDistFilterGetSlot(sq, slot_idx) + 64;
	uint8		nlines = sq->b1_lines;

	for (uint8 c = 0; c < nlines; c++)
		__builtin_prefetch(p + ((Size) c << 6), 0, 2);
}

static inline void
HnswDistFilterPrefetchSlotB2InL1(const HnswDistFilterQuery *sq, int32 l1_slot_idx)
{
	const char *p = (const char *) HnswDistFilterGetSlot(sq, l1_slot_idx) + 64 + sq->b1_bytes;
	uint8		nlines = sq->b1_lines;

	for (uint8 c = 0; c < nlines; c++)
		__builtin_prefetch(p + ((Size) c << 6), 0, 2);
}

static inline void
HnswDistFilterPrefetchSlotLoInL1(const HnswDistFilterQuery *sq, int32 l1_slot_idx)
{
	const char *p = (const char *) HnswDistFilterGetSlot(sq, l1_slot_idx) + 64 + 2 * sq->b1_bytes;
	uint8		nlines = sq->lo2_lines;

	for (uint8 c = 0; c < nlines; c++)
		__builtin_prefetch(p + ((Size) c << 6), 0, 2);
}

static inline void
HnswDistFilterPrefetchSlotL2(const HnswDistFilterQuery *sq, int32 l2_slot_idx, uint8 payload_lines)
{
	const char *p = (const char *) HnswDistFilterGetSlot(sq, l2_slot_idx);

	for (uint8 c = 0; c <= payload_lines; c++)
		__builtin_prefetch(p + ((Size) c << 6), 0, 2);
}

#ifdef HNSW_DIST_FILTER_CAN_AVX2
HNSW_DIST_FILTER_TARGET_AVX2
static inline int32
HnswDistFilterDot1BitPlaneAvx2(const int8 *q_i8, const uint8 *plane, int nchunks1)
{
	const __m256i mask_01 = _mm256_set1_epi8(0x01);
	const __m256i ones = _mm256_set1_epi16(1);
	__m256i		acc0 = _mm256_setzero_si256();
	__m256i		acc1 = _mm256_setzero_si256();
	__m256i		sum;
	__m128i		s128;

	for (int c = 0; c < nchunks1; c++)
	{
		__m256i		x = _mm256_loadu_si256((const __m256i *) (plane + (c << 5)));
		const int8 *qp = q_i8 + (c << 8);
		__m256i		p01 = _mm256_add_epi16(
			_mm256_maddubs_epi16(_mm256_and_si256(x, mask_01), _mm256_loadu_si256((const __m256i *) (qp + 0))),
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 1), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 32))));
		__m256i		p23 = _mm256_add_epi16(
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 2), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 64))),
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 3), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 96))));
		__m256i		p45 = _mm256_add_epi16(
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 4), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 128))),
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 5), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 160))));
		__m256i		p67 = _mm256_add_epi16(
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 6), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 192))),
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 7), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 224))));

		acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_add_epi16(p01, p23), ones));
		acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_add_epi16(p45, p67), ones));
	}

	sum = _mm256_add_epi32(acc0, acc1);
	s128 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
	s128 = _mm_hadd_epi32(s128, s128);
	s128 = _mm_hadd_epi32(s128, s128);
	return _mm_cvtsi128_si32(s128);
}

HNSW_DIST_FILTER_TARGET_VNNI
static inline int32
HnswDistFilterDot1BitPlaneVnni(const int8 *q_i8, const uint8 *plane, int nchunks1)
{
	const __m256i mask_01 = _mm256_set1_epi8(0x01);
	__m256i		acc0 = _mm256_setzero_si256();
	__m256i		acc1 = _mm256_setzero_si256();
	__m256i		acc2 = _mm256_setzero_si256();
	__m256i		acc3 = _mm256_setzero_si256();
	__m256i		sum;
	__m128i		s128;

	for (int c = 0; c < nchunks1; c++)
	{
		__m256i		x = _mm256_loadu_si256((const __m256i *) (plane + (c << 5)));
		const int8 *qp = q_i8 + (c << 8);

		acc0 = _mm256_dpbusd_epi32(acc0, _mm256_and_si256(x, mask_01), _mm256_loadu_si256((const __m256i *) (qp + 0)));
		acc1 = _mm256_dpbusd_epi32(acc1, _mm256_and_si256(_mm256_srli_epi16(x, 1), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 32)));
		acc2 = _mm256_dpbusd_epi32(acc2, _mm256_and_si256(_mm256_srli_epi16(x, 2), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 64)));
		acc3 = _mm256_dpbusd_epi32(acc3, _mm256_and_si256(_mm256_srli_epi16(x, 3), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 96)));
		acc0 = _mm256_dpbusd_epi32(acc0, _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 128)));
		acc1 = _mm256_dpbusd_epi32(acc1, _mm256_and_si256(_mm256_srli_epi16(x, 5), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 160)));
		acc2 = _mm256_dpbusd_epi32(acc2, _mm256_and_si256(_mm256_srli_epi16(x, 6), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 192)));
		acc3 = _mm256_dpbusd_epi32(acc3, _mm256_and_si256(_mm256_srli_epi16(x, 7), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 224)));
	}

	sum = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
	s128 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
	s128 = _mm_hadd_epi32(s128, s128);
	s128 = _mm_hadd_epi32(s128, s128);
	return _mm_cvtsi128_si32(s128);
}

/*
 * Single-cache-line sliding byte mask for masked AVX2/VNNI tail reads.
 * For rem_bytes in 1..31, loading 32 bytes at offset (32 - rem_bytes) yields
 * 0xFF for bytes 0..rem_bytes-1 and 0x00 for bytes rem_bytes..31.
 */
static const uint8 hnsw_morphcache_tail_mask_bytes[64] = {
	0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
	0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
	0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
	0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
};

/*
 * Byte-granular 1-bit dot product (AVX2) with zero-padding SIMD over-read.
 * Caller guarantees plane has at least 32 readable bytes at the final chunk
 * (guaranteed by stack slack and the 4KB MorphCache tail guard allocation).
 */
HNSW_DIST_FILTER_TARGET_AVX2
static inline int32
HnswDistFilterDot1BitBytesAvx2(const int8 *q_i8, const uint8 *plane, int nbytes)
{
	const __m256i mask_01 = _mm256_set1_epi8(0x01);
	const __m256i ones = _mm256_set1_epi16(1);
	__m256i		acc0 = _mm256_setzero_si256();
	__m256i		acc1 = _mm256_setzero_si256();
	int			full_chunks = nbytes >> 5;
	int			rem_bytes = nbytes & 31;
	__m256i		sum;
	__m128i		s128;

	for (int c = 0; c < full_chunks; c++)
	{
		__m256i		x = _mm256_loadu_si256((const __m256i *) (plane + (c << 5)));
		const int8 *qp = q_i8 + (c << 8);
		__m256i		p01 = _mm256_add_epi16(
			_mm256_maddubs_epi16(_mm256_and_si256(x, mask_01), _mm256_loadu_si256((const __m256i *) (qp + 0))),
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 1), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 32))));
		__m256i		p23 = _mm256_add_epi16(
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 2), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 64))),
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 3), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 96))));
		__m256i		p45 = _mm256_add_epi16(
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 4), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 128))),
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 5), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 160))));
		__m256i		p67 = _mm256_add_epi16(
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 6), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 192))),
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 7), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 224))));

		acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_add_epi16(p01, p23), ones));
		acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_add_epi16(p45, p67), ones));
	}

	if (rem_bytes > 0)
	{
		__m256i		tmask = _mm256_loadu_si256((const __m256i *) (hnsw_morphcache_tail_mask_bytes + (32 - rem_bytes)));
		__m256i		x = _mm256_and_si256(_mm256_loadu_si256((const __m256i *) (plane + (full_chunks << 5))), tmask);
		const int8 *qp = q_i8 + (full_chunks << 8);
		__m256i		p01 = _mm256_add_epi16(
			_mm256_maddubs_epi16(_mm256_and_si256(x, mask_01), _mm256_loadu_si256((const __m256i *) (qp + 0))),
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 1), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 32))));
		__m256i		p23 = _mm256_add_epi16(
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 2), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 64))),
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 3), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 96))));
		__m256i		p45 = _mm256_add_epi16(
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 4), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 128))),
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 5), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 160))));
		__m256i		p67 = _mm256_add_epi16(
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 6), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 192))),
			_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 7), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 224))));

		acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_add_epi16(p01, p23), ones));
		acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_add_epi16(p45, p67), ones));
	}

	sum = _mm256_add_epi32(acc0, acc1);
	s128 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
	s128 = _mm_hadd_epi32(s128, s128);
	s128 = _mm_hadd_epi32(s128, s128);
	return _mm_cvtsi128_si32(s128);
}

HNSW_DIST_FILTER_TARGET_VNNI
static inline int32
HnswDistFilterDot1BitBytesVnni(const int8 *q_i8, const uint8 *plane, int nbytes)
{
	const __m256i mask_01 = _mm256_set1_epi8(0x01);
	__m256i		acc0 = _mm256_setzero_si256();
	__m256i		acc1 = _mm256_setzero_si256();
	__m256i		acc2 = _mm256_setzero_si256();
	__m256i		acc3 = _mm256_setzero_si256();
	int			full_chunks = nbytes >> 5;
	int			rem_bytes = nbytes & 31;
	__m256i		sum;
	__m128i		s128;

	for (int c = 0; c < full_chunks; c++)
	{
		__m256i		x = _mm256_loadu_si256((const __m256i *) (plane + (c << 5)));
		const int8 *qp = q_i8 + (c << 8);

		acc0 = _mm256_dpbusd_epi32(acc0, _mm256_and_si256(x, mask_01), _mm256_loadu_si256((const __m256i *) (qp + 0)));
		acc1 = _mm256_dpbusd_epi32(acc1, _mm256_and_si256(_mm256_srli_epi16(x, 1), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 32)));
		acc2 = _mm256_dpbusd_epi32(acc2, _mm256_and_si256(_mm256_srli_epi16(x, 2), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 64)));
		acc3 = _mm256_dpbusd_epi32(acc3, _mm256_and_si256(_mm256_srli_epi16(x, 3), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 96)));
		acc0 = _mm256_dpbusd_epi32(acc0, _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 128)));
		acc1 = _mm256_dpbusd_epi32(acc1, _mm256_and_si256(_mm256_srli_epi16(x, 5), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 160)));
		acc2 = _mm256_dpbusd_epi32(acc2, _mm256_and_si256(_mm256_srli_epi16(x, 6), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 192)));
		acc3 = _mm256_dpbusd_epi32(acc3, _mm256_and_si256(_mm256_srli_epi16(x, 7), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 224)));
	}

	if (rem_bytes > 0)
	{
		__m256i		tmask = _mm256_loadu_si256((const __m256i *) (hnsw_morphcache_tail_mask_bytes + (32 - rem_bytes)));
		__m256i		x = _mm256_and_si256(_mm256_loadu_si256((const __m256i *) (plane + (full_chunks << 5))), tmask);
		const int8 *qp = q_i8 + (full_chunks << 8);

		acc0 = _mm256_dpbusd_epi32(acc0, _mm256_and_si256(x, mask_01), _mm256_loadu_si256((const __m256i *) (qp + 0)));
		acc1 = _mm256_dpbusd_epi32(acc1, _mm256_and_si256(_mm256_srli_epi16(x, 1), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 32)));
		acc2 = _mm256_dpbusd_epi32(acc2, _mm256_and_si256(_mm256_srli_epi16(x, 2), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 64)));
		acc3 = _mm256_dpbusd_epi32(acc3, _mm256_and_si256(_mm256_srli_epi16(x, 3), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 96)));
		acc0 = _mm256_dpbusd_epi32(acc0, _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 128)));
		acc1 = _mm256_dpbusd_epi32(acc1, _mm256_and_si256(_mm256_srli_epi16(x, 5), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 160)));
		acc2 = _mm256_dpbusd_epi32(acc2, _mm256_and_si256(_mm256_srli_epi16(x, 6), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 192)));
		acc3 = _mm256_dpbusd_epi32(acc3, _mm256_and_si256(_mm256_srli_epi16(x, 7), mask_01), _mm256_loadu_si256((const __m256i *) (qp + 224)));
	}

	sum = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
	s128 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
	s128 = _mm_hadd_epi32(s128, s128);
	s128 = _mm_hadd_epi32(s128, s128);
	return _mm_cvtsi128_si32(s128);
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline int32
HnswDistFilterDot2BitPlaneAvx2(const int8 *q_i8, const uint8 *plane, int nchunks)
{
	const __m256i mask_03 = _mm256_set1_epi8(0x03);
	const __m256i ones = _mm256_set1_epi16(1);
	__m256i		acc0 = _mm256_setzero_si256();
	__m256i		acc1 = _mm256_setzero_si256();
	__m256i		sum;
	__m128i		s128;

	for (int c = 0; c < nchunks; c++)
	{
		__m256i		x = _mm256_loadu_si256((const __m256i *) (plane + (c << 5)));
		__m256i		x0 = _mm256_and_si256(x, mask_03);
		__m256i		x1 = _mm256_and_si256(_mm256_srli_epi16(x, 2), mask_03);
		__m256i		x2 = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_03);
		__m256i		x3 = _mm256_and_si256(_mm256_srli_epi16(x, 6), mask_03);
		const int8 *qp = q_i8 + (c << 7);
		__m256i		p01 = _mm256_add_epi16(
			_mm256_maddubs_epi16(x0, _mm256_loadu_si256((const __m256i *) (qp + 0))),
			_mm256_maddubs_epi16(x1, _mm256_loadu_si256((const __m256i *) (qp + 32))));
		__m256i		p23 = _mm256_add_epi16(
			_mm256_maddubs_epi16(x2, _mm256_loadu_si256((const __m256i *) (qp + 64))),
			_mm256_maddubs_epi16(x3, _mm256_loadu_si256((const __m256i *) (qp + 96))));

		acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p01, ones));
		acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p23, ones));
	}

	sum = _mm256_add_epi32(acc0, acc1);
	s128 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
	s128 = _mm_hadd_epi32(s128, s128);
	s128 = _mm_hadd_epi32(s128, s128);
	return _mm_cvtsi128_si32(s128);
}

HNSW_DIST_FILTER_TARGET_VNNI
static inline int32
HnswDistFilterDot2BitPlaneVnni(const int8 *q_i8, const uint8 *plane, int nchunks)
{
	const __m256i mask_03 = _mm256_set1_epi8(0x03);
	__m256i		acc0 = _mm256_setzero_si256();
	__m256i		acc1 = _mm256_setzero_si256();
	__m256i		acc2 = _mm256_setzero_si256();
	__m256i		acc3 = _mm256_setzero_si256();
	__m256i		sum;
	__m128i		s128;

	for (int c = 0; c < nchunks; c++)
	{
		__m256i		x = _mm256_loadu_si256((const __m256i *) (plane + (c << 5)));
		__m256i		x0 = _mm256_and_si256(x, mask_03);
		__m256i		x1 = _mm256_and_si256(_mm256_srli_epi16(x, 2), mask_03);
		__m256i		x2 = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_03);
		__m256i		x3 = _mm256_and_si256(_mm256_srli_epi16(x, 6), mask_03);
		const int8 *qp = q_i8 + (c << 7);

		acc0 = _mm256_dpbusd_epi32(acc0, x0, _mm256_loadu_si256((const __m256i *) (qp + 0)));
		acc1 = _mm256_dpbusd_epi32(acc1, x1, _mm256_loadu_si256((const __m256i *) (qp + 32)));
		acc2 = _mm256_dpbusd_epi32(acc2, x2, _mm256_loadu_si256((const __m256i *) (qp + 64)));
		acc3 = _mm256_dpbusd_epi32(acc3, x3, _mm256_loadu_si256((const __m256i *) (qp + 96)));
	}

	sum = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
	s128 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
	s128 = _mm_hadd_epi32(s128, s128);
	s128 = _mm_hadd_epi32(s128, s128);
	return _mm_cvtsi128_si32(s128);
}

static inline bool
HnswDistFilterCheckBound(const HnswDistFilterQuery *sq, float half_norm2_x, float inv_norm2_x,
						 float err_coef, float dot_est, float half_q_minus_max)
{
	float		target_dot = sq->is_l2 ?
		(half_q_minus_max + half_norm2_x) :
		half_q_minus_max;
	float		margin = target_dot - dot_est;
	float		cos2;
	float		one_minus_cos2;

	if (margin <= 0.0f)
		return true;

	cos2 = (dot_est * dot_est) * (sq->inv_norm2_q * inv_norm2_x);
	one_minus_cos2 = 1.0f - cos2;
	one_minus_cos2 = one_minus_cos2 < 0.05f ? 0.05f : one_minus_cos2;
	return (margin * margin < sq->ks2_norm2_q * err_coef * one_minus_cos2);
}

/* Stage 0/1 result: 0 = invalid/raced, 1 = prune, 2 = strong accept, 3 = need next stage */
typedef struct HnswDistFilterStage1State
{
	uint64		seq;
	uint64		blk_gen;
	BlockNumber blkno;
	OffsetNumber offno;
	uint16		bg_idx;
	uint16		sp_basis_epoch;
	uint8		cand_idx;
	bool		l1_was_hot;
	bool		needs_upgrade;
	int32		slot_idx;
	int32		l2_slot_idx;
	int32		dot_b3;
	int32		dot_hi2;
	float		half_norm2_x;
	float		inv_norm2_x;
	float		scale_x;
	float		err_coef_x;
	float		scale_hi;
	float		err_coef_hi;
	float		sp_mu_plus_top;
	float		sp_norm2_res;
	float		sp_sigma2_top;
}			HnswDistFilterStage1State;

static inline int
HnswDistFilterCheckBoundStage(const HnswDistFilterQuery *sq, float half_norm2_x, float inv_norm2_x,
							  float err_coef, float dot_est, float half_q_minus_max)
{
	float		target_dot = sq->is_l2 ?
		(half_q_minus_max + half_norm2_x) :
		half_q_minus_max;
	float		margin = target_dot - dot_est;
	float		cos2;
	float		one_minus_cos2;
	float		ks2_sigma2;

	cos2 = (dot_est * dot_est) * (sq->inv_norm2_q * inv_norm2_x);
	one_minus_cos2 = 1.0f - cos2;
	one_minus_cos2 = one_minus_cos2 < 0.05f ? 0.05f : one_minus_cos2;
	ks2_sigma2 = sq->ks2_norm2_q * err_coef * one_minus_cos2;

	if (margin <= 0.0f)
	{
		if (margin * margin >= 1.5f * ks2_sigma2)
			return 2;			/* High confidence better than maxDist */
		return 3;
	}
	return (margin * margin < ks2_sigma2) ? 3 : 1;
}

#define HNSW_DIST_FILTER_DEFINE_TRY_EVAL_B3(FN_NAME, ATTR, DOT1_FN) \
ATTR \
static inline int \
FN_NAME(const HnswDistFilterQuery *sq, int32 slot_idx, \
		BlockNumber blkno, OffsetNumber offno, \
		float half_q_minus_max, HnswDistFilterStage1State *st) \
{ \
	HnswDistFilterSlot *slot = HnswDistFilterGetSlot(sq, slot_idx); \
	HnswDistFilterSlotHeader *hdr = &slot->hdr; \
	uint64		s1; \
	uint64		s2; \
	uint64		blk_gen; \
	uint64		cur_gen; \
	float		half_norm2_x; \
	float		inv_norm2_x; \
	float		scale_x; \
	float		err_coef_x; \
	float		scale_hi; \
	float		err_coef_hi; \
	float		scale_b3; \
	float		err_coef_b3; \
	int32		dot_b3; \
	float		dot_est_b3; \
	uint32		bg_idx; \
	pg_atomic_uint64 *bg_ptr; \
	s1 = pg_atomic_read_u64(&hdr->seq); \
	if (unlikely((s1 & 1ULL) != 0)) \
		return 0; \
	pg_read_barrier(); \
	if (unlikely(hdr->dbOid != sq->dbOid || \
				 hdr->relNode != sq->relNode || \
				 hdr->blkno != blkno || \
				 hdr->offno != offno || \
				 hdr->dim != sq->dim)) \
		return 0; \
	blk_gen = hdr->blk_gen; \
	half_norm2_x = hdr->half_norm2_x; \
	inv_norm2_x = hdr->inv_norm2_x; \
	scale_x = hdr->scale_x; \
	err_coef_x = hdr->err_coef_x; \
	scale_hi = hdr->scale_hi; \
	err_coef_hi = hdr->err_coef_hi; \
	scale_b3 = hdr->scale_b3; \
	err_coef_b3 = hdr->err_coef_b3; \
	bg_idx = HnswDistFilterBlkGenIdx(sq->rel_hash, blkno); \
	bg_ptr = &hnsw_dist_filter_blk_gen[bg_idx]; \
	__builtin_prefetch(bg_ptr, 0, 3); \
	dot_b3 = DOT1_FN(sq->q_i8, slot->payload, (int) sq->nchunks1); \
	pg_read_barrier(); \
	s2 = pg_atomic_read_u64(&hdr->seq); \
	cur_gen = pg_atomic_read_u64(bg_ptr); \
	if (unlikely(s1 != s2 || (cur_gen & UINT64CONST(0xFFFF)) != 0 || cur_gen != blk_gen)) \
		return 0; \
	dot_est_b3 = sq->q_scale * (float) ((dot_b3 << 1) - sq->C_q) * scale_b3; \
	st->seq = s1; \
	st->blk_gen = blk_gen; \
	st->blkno = blkno; \
	st->offno = offno; \
	st->bg_idx = (uint16) bg_idx; \
	st->dot_b3 = dot_b3; \
	st->half_norm2_x = half_norm2_x; \
	st->inv_norm2_x = inv_norm2_x; \
	st->scale_x = scale_x; \
	st->err_coef_x = err_coef_x; \
	st->scale_hi = scale_hi; \
	st->err_coef_hi = err_coef_hi; \
	return HnswDistFilterCheckBoundStage(sq, half_norm2_x, inv_norm2_x, err_coef_b3, dot_est_b3, half_q_minus_max); \
}

/*
 * Stage 1 (b2 evaluation):
 * - For dim <= 2048 (sq->l1_has_b2 == true): b2 lives inside the L1 slot at
 *   slot->payload + sq->b1_bytes; returns 1 (prune), 2 (strong accept), or
 *   3 (uncertain -> probe Tier L2 for lo2).
 * - For dim > 2048 (sq->l1_has_b2 == false): b2 lives in the Tier L2 slot
 *   st->l2_slot_idx at l2_slot->payload; terminal check returning 1 (prune) or 2 (verify).
 */
#define HNSW_DIST_FILTER_DEFINE_TRY_EVAL_B2(FN_NAME, ATTR, DOT1_FN) \
ATTR \
static inline int \
FN_NAME(const HnswDistFilterQuery *sq, HnswDistFilterStage1State *st, float half_q_minus_max) \
{ \
	int32		dot_b2; \
	int32		dot_hi2; \
	uint64		s2; \
	uint64		cur_gen; \
	float		dot_est_hi; \
	if (sq->l1_has_b2) \
	{ \
		HnswDistFilterSlot *slot = HnswDistFilterGetSlot(sq, st->slot_idx); \
		const uint8 *b2_ptr = slot->payload + sq->b1_bytes; \
		dot_b2 = DOT1_FN(sq->q_i8, b2_ptr, (int) sq->nchunks1); \
		pg_read_barrier(); \
		s2 = pg_atomic_read_u64(&slot->hdr.seq); \
		cur_gen = pg_atomic_read_u64(&hnsw_dist_filter_blk_gen[st->bg_idx]); \
		if (unlikely(st->seq != s2 || (cur_gen & UINT64CONST(0xFFFF)) != 0 || cur_gen != st->blk_gen)) \
			return 0; \
		dot_hi2 = (st->dot_b3 << 1) + dot_b2; \
		st->dot_hi2 = dot_hi2; \
		dot_est_hi = sq->q_scale * (float) ((dot_hi2 << 2) - sq->six_C_q) * st->scale_hi; \
		return HnswDistFilterCheckBoundStage(sq, st->half_norm2_x, st->inv_norm2_x, st->err_coef_hi, dot_est_hi, half_q_minus_max); \
	} \
	else \
	{ \
		HnswDistFilterSlot *l2_slot = HnswDistFilterGetSlot(sq, st->l2_slot_idx); \
		HnswDistFilterSlotHeader *l2_hdr = &l2_slot->hdr; \
		uint64		l2_s1 = pg_atomic_read_u64(&l2_hdr->seq); \
		if (unlikely((l2_s1 & 1ULL) != 0)) \
			return 0; \
		pg_read_barrier(); \
		if (unlikely(l2_hdr->dbOid != sq->dbOid || \
					 l2_hdr->relNode != sq->relNode || \
					 l2_hdr->blkno != st->blkno || \
					 l2_hdr->offno != st->offno || \
					 l2_hdr->dim != (sq->dim | HNSW_DIST_FILTER_L2_FLAG) || \
					 l2_hdr->blk_gen != st->blk_gen)) \
			return 0; \
		dot_b2 = DOT1_FN(sq->q_i8, l2_slot->payload, (int) sq->nchunks1); \
		pg_read_barrier(); \
		s2 = pg_atomic_read_u64(&l2_hdr->seq); \
		cur_gen = pg_atomic_read_u64(&hnsw_dist_filter_blk_gen[st->bg_idx]); \
		if (unlikely(l2_s1 != s2 || (cur_gen & UINT64CONST(0xFFFF)) != 0 || cur_gen != st->blk_gen)) \
			return 0; \
		HnswDistFilterMarkRef(st->l2_slot_idx); \
		dot_hi2 = (st->dot_b3 << 1) + dot_b2; \
		st->dot_hi2 = dot_hi2; \
		dot_est_hi = sq->q_scale * (float) ((dot_hi2 << 2) - sq->six_C_q) * st->scale_hi; \
		return HnswDistFilterCheckBound(sq, st->half_norm2_x, st->inv_norm2_x, \
										st->err_coef_hi, dot_est_hi, half_q_minus_max) ? 2 : 1; \
	} \
}

/*
 * Stage 2 (lo2 evaluation: inline inside L1 for dim <= 512, or from Tier L2 for 513..2048):
 */
#define HNSW_DIST_FILTER_DEFINE_TRY_EVAL_LO(FN_NAME, ATTR, DOT2_FN) \
ATTR \
static inline bool \
FN_NAME(const HnswDistFilterQuery *sq, const HnswDistFilterStage1State *st, \
		float half_q_minus_max, bool *keep_out) \
{ \
	int32		dot_lo2; \
	uint64		s2; \
	uint64		cur_gen; \
	float		dot_est_full; \
	if (sq->l1_has_lo2) \
	{ \
		HnswDistFilterSlot *slot = HnswDistFilterGetSlot(sq, st->slot_idx); \
		const uint8 *lo_ptr = slot->payload + 2 * sq->b1_bytes; \
		dot_lo2 = DOT2_FN(sq->q_i8, lo_ptr, (int) sq->nchunks); \
		pg_read_barrier(); \
		s2 = pg_atomic_read_u64(&slot->hdr.seq); \
		cur_gen = pg_atomic_read_u64(&hnsw_dist_filter_blk_gen[st->bg_idx]); \
		if (unlikely(st->seq != s2 || (cur_gen & UINT64CONST(0xFFFF)) != 0 || cur_gen != st->blk_gen)) \
			return false; \
	} \
	else \
	{ \
		HnswDistFilterSlot *l2_slot = HnswDistFilterGetSlot(sq, st->l2_slot_idx); \
		HnswDistFilterSlotHeader *l2_hdr = &l2_slot->hdr; \
		uint64		l2_s1 = pg_atomic_read_u64(&l2_hdr->seq); \
		if (unlikely((l2_s1 & 1ULL) != 0)) \
			return false; \
		pg_read_barrier(); \
		if (unlikely(l2_hdr->dbOid != sq->dbOid || \
					 l2_hdr->relNode != sq->relNode || \
					 l2_hdr->blkno != st->blkno || \
					 l2_hdr->offno != st->offno || \
					 l2_hdr->dim != (sq->dim | HNSW_DIST_FILTER_L2_FLAG) || \
					 l2_hdr->blk_gen != st->blk_gen)) \
			return false; \
		dot_lo2 = DOT2_FN(sq->q_i8, l2_slot->payload, (int) sq->nchunks); \
		pg_read_barrier(); \
		s2 = pg_atomic_read_u64(&l2_hdr->seq); \
		cur_gen = pg_atomic_read_u64(&hnsw_dist_filter_blk_gen[st->bg_idx]); \
		if (unlikely(l2_s1 != s2 || (cur_gen & UINT64CONST(0xFFFF)) != 0 || cur_gen != st->blk_gen)) \
			return false; \
		HnswDistFilterMarkRef(st->l2_slot_idx); \
	} \
	dot_est_full = sq->q_scale * ((float) ((st->dot_hi2 << 2) + dot_lo2) - 7.5f * (float) sq->C_q) * st->scale_x; \
	*keep_out = HnswDistFilterCheckBound(sq, st->half_norm2_x, st->inv_norm2_x, \
										 st->err_coef_x, dot_est_full, half_q_minus_max); \
	return true; \
}

HNSW_DIST_FILTER_DEFINE_TRY_EVAL_B3(HnswDistFilterTryEvalB3Avx2, HNSW_DIST_FILTER_TARGET_AVX2, HnswDistFilterDot1BitPlaneAvx2)
HNSW_DIST_FILTER_DEFINE_TRY_EVAL_B3(HnswDistFilterTryEvalB3Vnni, HNSW_DIST_FILTER_TARGET_VNNI, HnswDistFilterDot1BitPlaneVnni)
HNSW_DIST_FILTER_DEFINE_TRY_EVAL_B2(HnswDistFilterTryEvalB2Avx2, HNSW_DIST_FILTER_TARGET_AVX2, HnswDistFilterDot1BitPlaneAvx2)
HNSW_DIST_FILTER_DEFINE_TRY_EVAL_B2(HnswDistFilterTryEvalB2Vnni, HNSW_DIST_FILTER_TARGET_VNNI, HnswDistFilterDot1BitPlaneVnni)
HNSW_DIST_FILTER_DEFINE_TRY_EVAL_LO(HnswDistFilterTryEvalLoAvx2, HNSW_DIST_FILTER_TARGET_AVX2, HnswDistFilterDot2BitPlaneAvx2)
HNSW_DIST_FILTER_DEFINE_TRY_EVAL_LO(HnswDistFilterTryEvalLoVnni, HNSW_DIST_FILTER_TARGET_VNNI, HnswDistFilterDot2BitPlaneVnni)
#endif

#endif							/* HNSWDISTFILTER_H */
