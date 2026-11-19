/* Lockless blk_gen + Calico-validated 3-stage [b3 | b2 | lo2] 4-bit RaBitQ distance filter cache. */
#ifndef HNSWDISTFILTER_H
#define HNSWDISTFILTER_H

#include "postgres.h"
#include <math.h>
#include "port/atomics.h"
#include "storage/block.h"
#include "storage/off.h"
#include "storage/relfilelocator.h"
#include "vector.h"

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#define HNSW_DIST_FILTER_CAN_AVX2 1
#define HNSW_DIST_FILTER_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define HNSW_DIST_FILTER_TARGET_VNNI __attribute__((target("avx2,fma,avxvnni")))
#else
#define HNSW_DIST_FILTER_TARGET_AVX2
#define HNSW_DIST_FILTER_TARGET_VNNI
#endif

#define HNSW_DIST_FILTER_MIN_DIM		513
#define HNSW_DIST_FILTER_MAX_CHUNKS	12
#define HNSW_DIST_FILTER_MAX_CHUNKS1	((HNSW_DIST_FILTER_MAX_CHUNKS + 1) >> 1)	/* 6 */
#define HNSW_DIST_FILTER_MAX_DIM		(HNSW_DIST_FILTER_MAX_CHUNKS * 128)	/* 1536 */
#define HNSW_DIST_FILTER_BIT_BYTES	(HNSW_DIST_FILTER_MAX_DIM / 8)		/* 192 */
#define HNSW_DIST_FILTER_STAGE_BYTES	(HNSW_DIST_FILTER_MAX_DIM / 4)		/* 384 */
#define HNSW_DIST_FILTER_WAYS		8
#define HNSW_DIST_FILTER_SIGMA_K		2.0f
#define HNSW_DIST_FILTER_BLKGEN_BUCKETS	4096U
#define HNSW_DIST_FILTER_BLKGEN_MASK		(HNSW_DIST_FILTER_BLKGEN_BUCKETS - 1U)

typedef struct HnswDistFilterBucketTags
{
	uint64		fp[HNSW_DIST_FILTER_WAYS];
}			HnswDistFilterBucketTags;

typedef struct HnswDistFilterSlot
{
	pg_atomic_uint64 seq;		/* even = valid, odd = update in progress (8B) */
	Oid			dbOid;			/* 4B */
	RelFileNumber relNode;		/* 4B */
	BlockNumber blkno;			/* 4B */
	OffsetNumber offno;			/* 2B */
	uint16		dim;			/* 2B */
	uint64		blk_gen;		/* 8B: (write_seq << 16) | 0 */
	float		half_norm2_x;	/* 4B (0.5 * ||x||^2) */
	float		inv_norm2_x;	/* 4B */
	float		scale_x;		/* 4B */
	float		err_coef_x;		/* 4B */
	float		scale_hi;		/* 4B */
	float		err_coef_hi;	/* 4B */
	float		scale_b3;		/* 4B */
	float		err_coef_b3;	/* 4B -> total header = 64B (line 0) */
	uint8		b3[HNSW_DIST_FILTER_BIT_BYTES];		/* 192B (lines 1..3) */
	uint8		b2[HNSW_DIST_FILTER_BIT_BYTES];		/* 192B (lines 4..6) */
	uint8		lo2[HNSW_DIST_FILTER_STAGE_BYTES];	/* 384B (lines 7..12) -> total 832B */
}			HnswDistFilterSlot;

typedef struct HnswDistFilterQuery
{
	bool		active;
	bool		is_l2;
	uint16		dim;
	uint16		nchunks;
	uint16		nchunks1;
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
}			HnswDistFilterQuery;

extern PGDLLIMPORT bool hnsw_enable_dist_filter;
extern PGDLLIMPORT int hnsw_dist_filter_cache_mb;
extern PGDLLIMPORT bool hnsw_dist_filter_cpu_ok;
extern PGDLLIMPORT bool hnsw_dist_filter_cpu_vnni;
extern PGDLLIMPORT HnswDistFilterBucketTags *hnsw_dist_filter_tags;
extern PGDLLIMPORT HnswDistFilterSlot *hnsw_dist_filter_slots;
extern PGDLLIMPORT pg_atomic_uint64 *hnsw_dist_filter_blk_gen;
extern PGDLLIMPORT uint32 hnsw_dist_filter_bucket_mask;

extern Size HnswDistFilterShmemSize(void);
extern void HnswDistFilterShmemRequest(void);
extern void HnswDistFilterShmemStartup(void);

extern void HnswDistFilterPrepareQuery(HnswDistFilterQuery *sq,
								   Oid dbOid, RelFileNumber relNode,
								   bool is_l2, const Vector *queryVec);

extern void HnswDistFilterInsert(const HnswDistFilterQuery *sq,
							 BlockNumber blkno, OffsetNumber offno,
							 void *entry_ptr, uint64 opt_ver,
							 const float *x_vec);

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

static inline void
HnswDistFilterPrefetchTagsFromHash(uint64 h)
{
	__builtin_prefetch(&hnsw_dist_filter_tags[(uint32) h & hnsw_dist_filter_bucket_mask], 0, 2);
	__builtin_prefetch(&hnsw_dist_filter_tags[(uint32) (h >> 32) & hnsw_dist_filter_bucket_mask], 0, 2);
}

#ifdef HNSW_DIST_FILTER_CAN_AVX2
HNSW_DIST_FILTER_TARGET_AVX2
static inline int32
HnswDistFilterLookupFromHashAvx2(uint64 h, uint64 tag)
{
	uint32		b1 = (uint32) h & hnsw_dist_filter_bucket_mask;
	const uint64 *fp1 = hnsw_dist_filter_tags[b1].fp;
	__m256i		vt = _mm256_set1_epi64x((long long) tag);
	__m256i		lo = _mm256_loadu_si256((const __m256i *) fp1);
	__m256i		hi = _mm256_loadu_si256((const __m256i *) (fp1 + 4));
	int			m0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(lo, vt)));
	int			m1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(hi, vt)));
	int			m = m0 | (m1 << 4);
	uint32		b2;
	const uint64 *fp2;

	if (m != 0)
		return (int32) ((b1 << 3) | (uint32) __builtin_ctz(m));

	b2 = (uint32) (h >> 32) & hnsw_dist_filter_bucket_mask;
	if (b2 == b1)
		return -1;
	fp2 = hnsw_dist_filter_tags[b2].fp;
	lo = _mm256_loadu_si256((const __m256i *) fp2);
	hi = _mm256_loadu_si256((const __m256i *) (fp2 + 4));
	m0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(lo, vt)));
	m1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(hi, vt)));
	m = m0 | (m1 << 4);
	if (m != 0)
		return (int32) ((b2 << 3) | (uint32) __builtin_ctz(m));
	return -1;
}
#endif

static inline void
HnswDistFilterPrefetchSlotHeader(int32 slot_idx)
{
	__builtin_prefetch(&hnsw_dist_filter_slots[slot_idx], 0, 2);
}

static inline void
HnswDistFilterPrefetchSlotB3(int32 slot_idx)
{
	const char *p = (const char *) &hnsw_dist_filter_slots[slot_idx];

	/* Stage 0 reads 3 cache lines of b3 (bytes 64..255). */
	__builtin_prefetch(p + 64, 0, 2);
	__builtin_prefetch(p + 128, 0, 2);
	__builtin_prefetch(p + 192, 0, 2);
}

static inline void
HnswDistFilterPrefetchSlotB2(int32 slot_idx)
{
	const char *p = (const char *) &hnsw_dist_filter_slots[slot_idx];

	/* Stage 1 reads 3 cache lines of b2 (bytes 256..447). */
	__builtin_prefetch(p + 256, 0, 2);
	__builtin_prefetch(p + 320, 0, 2);
	__builtin_prefetch(p + 384, 0, 2);
}

static inline void
HnswDistFilterPrefetchSlotLo2(int32 slot_idx)
{
	const char *p = (const char *) &hnsw_dist_filter_slots[slot_idx];

	/* Stage 2 reads all 6 cache lines of lo2 (bytes 448..831). */
	__builtin_prefetch(p + 448, 0, 2);
	__builtin_prefetch(p + 512, 0, 2);
	__builtin_prefetch(p + 576, 0, 2);
	__builtin_prefetch(p + 640, 0, 2);
	__builtin_prefetch(p + 704, 0, 2);
	__builtin_prefetch(p + 768, 0, 2);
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
	uint16		bg_idx;
	uint8		cand_idx;
	int32		slot_idx;
	int32		dot_b3;
	int32		dot_hi2;
	float		half_norm2_x;
	float		inv_norm2_x;
	float		scale_x;
	float		err_coef_x;
	float		scale_hi;
	float		err_coef_hi;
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
	HnswDistFilterSlot *slot = &hnsw_dist_filter_slots[slot_idx]; \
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
	s1 = pg_atomic_read_u64(&slot->seq); \
	if (unlikely((s1 & 1ULL) != 0)) \
		return 0; \
	pg_read_barrier(); \
	if (unlikely(slot->dbOid != sq->dbOid || \
				 slot->relNode != sq->relNode || \
				 slot->blkno != blkno || \
				 slot->offno != offno || \
				 slot->dim != sq->dim)) \
		return 0; \
	blk_gen = slot->blk_gen; \
	half_norm2_x = slot->half_norm2_x; \
	inv_norm2_x = slot->inv_norm2_x; \
	scale_x = slot->scale_x; \
	err_coef_x = slot->err_coef_x; \
	scale_hi = slot->scale_hi; \
	err_coef_hi = slot->err_coef_hi; \
	scale_b3 = slot->scale_b3; \
	err_coef_b3 = slot->err_coef_b3; \
	bg_idx = HnswDistFilterBlkGenIdx(sq->rel_hash, blkno); \
	bg_ptr = &hnsw_dist_filter_blk_gen[bg_idx]; \
	__builtin_prefetch(bg_ptr, 0, 3); \
	dot_b3 = DOT1_FN(sq->q_i8, slot->b3, (int) sq->nchunks1); \
	pg_read_barrier(); \
	s2 = pg_atomic_read_u64(&slot->seq); \
	cur_gen = pg_atomic_read_u64(bg_ptr); \
	if (unlikely(s1 != s2 || (cur_gen & UINT64CONST(0xFFFF)) != 0 || cur_gen != blk_gen)) \
		return 0; \
	dot_est_b3 = sq->q_scale * (float) ((dot_b3 << 1) - sq->C_q) * scale_b3; \
	st->seq = s1; \
	st->blk_gen = blk_gen; \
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

#define HNSW_DIST_FILTER_DEFINE_TRY_EVAL_B2(FN_NAME, ATTR, DOT1_FN) \
ATTR \
static inline int \
FN_NAME(const HnswDistFilterQuery *sq, HnswDistFilterStage1State *st, float half_q_minus_max) \
{ \
	HnswDistFilterSlot *slot = &hnsw_dist_filter_slots[st->slot_idx]; \
	int32		dot_b2; \
	int32		dot_hi2; \
	uint64		s2; \
	uint64		cur_gen; \
	float		dot_est_hi; \
	dot_b2 = DOT1_FN(sq->q_i8, slot->b2, (int) sq->nchunks1); \
	pg_read_barrier(); \
	s2 = pg_atomic_read_u64(&slot->seq); \
	cur_gen = pg_atomic_read_u64(&hnsw_dist_filter_blk_gen[st->bg_idx]); \
	if (unlikely(st->seq != s2 || (cur_gen & UINT64CONST(0xFFFF)) != 0 || cur_gen != st->blk_gen)) \
		return 0; \
	dot_hi2 = (st->dot_b3 << 1) + dot_b2; \
	st->dot_hi2 = dot_hi2; \
	dot_est_hi = sq->q_scale * (float) ((dot_hi2 << 2) - sq->six_C_q) * st->scale_hi; \
	return HnswDistFilterCheckBoundStage(sq, st->half_norm2_x, st->inv_norm2_x, st->err_coef_hi, dot_est_hi, half_q_minus_max); \
}

#define HNSW_DIST_FILTER_DEFINE_TRY_EVAL_LO(FN_NAME, ATTR, DOT2_FN) \
ATTR \
static inline bool \
FN_NAME(const HnswDistFilterQuery *sq, const HnswDistFilterStage1State *st, \
		float half_q_minus_max, bool *keep_out) \
{ \
	HnswDistFilterSlot *slot = &hnsw_dist_filter_slots[st->slot_idx]; \
	int32		dot_lo2; \
	uint64		s3; \
	uint64		cur_gen; \
	float		dot_est_full; \
	dot_lo2 = DOT2_FN(sq->q_i8, slot->lo2, (int) sq->nchunks); \
	pg_read_barrier(); \
	s3 = pg_atomic_read_u64(&slot->seq); \
	cur_gen = pg_atomic_read_u64(&hnsw_dist_filter_blk_gen[st->bg_idx]); \
	if (unlikely(st->seq != s3 || (cur_gen & UINT64CONST(0xFFFF)) != 0 || cur_gen != st->blk_gen)) \
		return false; \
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
