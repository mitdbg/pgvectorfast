/*
 * Lockless blk_gen + Calico-validated Dimension-Inverse Two-Tier Split Bit-Plane
 * [Tier L1: Base (b3+b2 for <=2048d, b3 for >2048d) | Tier L2: On-Uncertainty Refinement (lo2 for <=2048d, b2 for >2048d)]
 * RaBitQ distance filter cache (256d..4096d, vector & halfvec, in-memory & OOM adaptive).
 */
#include "postgres.h"

#include <math.h>

#include "calico_internal.h"
#include "hnswdistfilter.h"
#include "vector_simd.h"
#include "miscadmin.h"
#include "storage/bufmgr.h"
#include "storage/ipc.h"
#include "storage/shmem.h"

StaticAssertDecl(sizeof(HnswDistFilterBucketTags) == 192,
				 "HnswDistFilterBucketTags must occupy three 64B cache lines");
StaticAssertDecl(sizeof(HnswDistFilterArenaLine) == 64,
				 "HnswDistFilterArenaLine must occupy one 64B cache line");
StaticAssertDecl(sizeof(HnswDistFilterSlotHeader) == 64,
				 "HnswDistFilterSlotHeader must occupy one 64B cache line");

bool		hnsw_enable_dist_filter = true;
int			hnsw_dist_filter_mode = HNSW_DF_MODE_BITPLANE;
int			hnsw_spectral_max_tiers = 2;
int			hnsw_dist_filter_cache_mb = -1;
bool		hnsw_dist_filter_cpu_ok = false;
bool		hnsw_dist_filter_cpu_vnni = false;
HnswDistFilterBucketTags *hnsw_dist_filter_tags = NULL;
HnswDistFilterArenaLine *hnsw_dist_filter_arena = NULL;
pg_atomic_uint64 *hnsw_dist_filter_blk_gen = NULL;
pg_atomic_uint32 *hnsw_dist_filter_clock = NULL;
pg_atomic_uint32 *hnsw_dist_filter_group_mode = NULL;
uint32		hnsw_dist_filter_buckets = 0;
HnswDistFilterStats hnsw_dist_filter_stats = {0};

typedef struct HnswSpectralEpochData
{
	uint32		epoch_id;
	bool		valid;
	bool		r_active;
	bool		use_mu;
	float		norm2_mu;
	float		eta_captured;
	uint16		mu_fp16[HNSW_DIST_FILTER_MAX_DIM];
	uint16		U_r_fp16[HNSW_SPECTRAL_RANK][HNSW_DIST_FILTER_MAX_DIM];
}			HnswSpectralEpochData;

typedef struct HnswSpectralRelState
{
	Oid			dbOid;
	RelFileNumber relNode;
	uint16		dim;
	pg_atomic_uint32 lock;
	pg_atomic_uint64 seen_count;
	uint32		curr_epoch;
	uint32		res_count;
	uint32		last_recompute_seen;
	uint32		rng_state;
	uint32		active_epoch_idx;
	HnswSpectralEpochData epochs[HNSW_SPECTRAL_MAX_EPOCHS];
	uint16		reservoir_fp16[HNSW_SPECTRAL_RESERVOIR_CAP][HNSW_DIST_FILTER_MAX_DIM];
}			HnswSpectralRelState;

static HnswSpectralRelState *hnsw_spectral_rels = NULL;

static float hnsw_dist_filter_signs[2][HNSW_DIST_FILTER_MAX_DIM];
static bool hnsw_dist_filter_signs_ready = false;

static void
HnswDistFilterEnsureSigns(void)
{
	uint64		s0 = UINT64CONST(0x9e3779b97f4a7c15);
	uint64		s1 = UINT64CONST(0xbf58476d1ce4e5b9);
	int			i;

	if (likely(hnsw_dist_filter_signs_ready))
		return;

	for (i = 0; i < HNSW_DIST_FILTER_MAX_DIM; i++)
	{
		s0 = hnsw_dist_filter_mix64(s0 + (uint64) i);
		s1 = hnsw_dist_filter_mix64(s1 + (uint64) i);
		hnsw_dist_filter_signs[0][i] = (s0 & 1ULL) ? 1.0f : -1.0f;
		hnsw_dist_filter_signs[1][i] = (s1 & 1ULL) ? 1.0f : -1.0f;
	}
	pg_write_barrier();
	hnsw_dist_filter_signs_ready = true;
}

static uint32
HnswDistFilterResolveBuckets(void)
{
	Size		per_bucket = sizeof(HnswDistFilterBucketTags) +
		(Size) HNSW_DIST_FILTER_GROUP_LINES * sizeof(HnswDistFilterArenaLine) +
		2 * sizeof(pg_atomic_uint32);
	Size		max_buckets = ((Size) 1U << 26) - 1U;
	Size		budget;
	Size		buckets;

	if (!hnsw_enable_dist_filter || hnsw_dist_filter_cache_mb == 0)
		return 0;

	if (hnsw_dist_filter_cache_mb < 0)
		budget = ((Size) NBuffers * (Size) BLCKSZ) / 5U; /* ~20% of shared_buffers */
	else
		budget = (Size) hnsw_dist_filter_cache_mb << 20;

	buckets = budget / per_bucket;
	if (buckets == 0)
		return 0;
	if (buckets > max_buckets)
		buckets = max_buckets;

	return (uint32) buckets;
}

Size
HnswDistFilterShmemSize(void)
{
	uint32		buckets = HnswDistFilterResolveBuckets();
	Size		sz = 0;

	if (buckets == 0)
		return 0;

	sz = MAXALIGN(64);
	sz = add_size(sz, mul_size((Size) buckets, sizeof(HnswDistFilterBucketTags)));
	sz = add_size(sz, mul_size((Size) buckets * HNSW_DIST_FILTER_GROUP_LINES,
							   sizeof(HnswDistFilterArenaLine)));
	sz = add_size(sz, mul_size((Size) HNSW_DIST_FILTER_BLKGEN_BUCKETS, sizeof(pg_atomic_uint64)));
	sz = add_size(sz, mul_size((Size) buckets, sizeof(pg_atomic_uint32)));
	sz = add_size(sz, mul_size((Size) buckets, sizeof(pg_atomic_uint32)));
	sz = add_size(sz, mul_size((Size) HNSW_SPECTRAL_MAX_RELS, sizeof(HnswSpectralRelState)));
	return sz;
}

void
HnswDistFilterShmemRequest(void)
{
	Size		sz = HnswDistFilterShmemSize();

	if (sz > 0)
		RequestAddinShmemSpace(sz);
}

void
HnswDistFilterShmemStartup(void)
{
	Size		sz;
	bool		found;
	char	   *base;
	uint32		buckets;

#ifdef HNSW_DIST_FILTER_CAN_AVX2
	hnsw_dist_filter_cpu_ok = __builtin_cpu_supports("avx2") &&
		__builtin_cpu_supports("fma") &&
		__builtin_cpu_supports("f16c");
	hnsw_dist_filter_cpu_vnni = hnsw_dist_filter_cpu_ok && __builtin_cpu_supports("avxvnni");
#else
	hnsw_dist_filter_cpu_ok = false;
	hnsw_dist_filter_cpu_vnni = false;
#endif
	HnswDistFilterEnsureSigns();

	buckets = HnswDistFilterResolveBuckets();
	sz = HnswDistFilterShmemSize();
	if (buckets == 0 || sz == 0 || !hnsw_dist_filter_cpu_ok)
	{
		hnsw_dist_filter_tags = NULL;
		hnsw_dist_filter_arena = NULL;
		hnsw_dist_filter_blk_gen = NULL;
		hnsw_dist_filter_clock = NULL;
		hnsw_dist_filter_group_mode = NULL;
		hnsw_spectral_rels = NULL;
		hnsw_dist_filter_buckets = 0;
		return;
	}

	base = (char *) ShmemInitStruct("hnsw dist filter cache", sz, &found);
	base = (char *) (((uintptr_t) base + 63U) & ~(uintptr_t) 63U);
	hnsw_dist_filter_tags = (HnswDistFilterBucketTags *) base;
	hnsw_dist_filter_arena = (HnswDistFilterArenaLine *) (
		base + (Size) buckets * sizeof(HnswDistFilterBucketTags));
	hnsw_dist_filter_blk_gen = (pg_atomic_uint64 *) (
		(char *) hnsw_dist_filter_arena +
		(Size) buckets * HNSW_DIST_FILTER_GROUP_LINES * sizeof(HnswDistFilterArenaLine));
	hnsw_dist_filter_clock = (pg_atomic_uint32 *) (
		(char *) hnsw_dist_filter_blk_gen +
		(Size) HNSW_DIST_FILTER_BLKGEN_BUCKETS * sizeof(pg_atomic_uint64));
	hnsw_dist_filter_group_mode = (pg_atomic_uint32 *) (
		(char *) hnsw_dist_filter_clock +
		(Size) buckets * sizeof(pg_atomic_uint32));
	hnsw_spectral_rels = (HnswSpectralRelState *) (
		(char *) hnsw_dist_filter_group_mode +
		(Size) buckets * sizeof(pg_atomic_uint32));
	hnsw_dist_filter_buckets = buckets;

	if (!found)
	{
		memset(hnsw_dist_filter_tags, 0, (Size) buckets * sizeof(HnswDistFilterBucketTags));
		memset(hnsw_dist_filter_arena, 0,
			   (Size) buckets * HNSW_DIST_FILTER_GROUP_LINES * sizeof(HnswDistFilterArenaLine));
		memset(hnsw_dist_filter_blk_gen, 0,
			   (Size) HNSW_DIST_FILTER_BLKGEN_BUCKETS * sizeof(pg_atomic_uint64));
		memset(hnsw_dist_filter_clock, 0, (Size) buckets * sizeof(pg_atomic_uint32));
		memset(hnsw_dist_filter_group_mode, 0, (Size) buckets * sizeof(pg_atomic_uint32));
		memset(hnsw_spectral_rels, 0,
			   (Size) HNSW_SPECTRAL_MAX_RELS * sizeof(HnswSpectralRelState));
	}
}

#ifdef HNSW_DIST_FILTER_CAN_AVX2
HNSW_DIST_FILTER_TARGET_AVX2
static inline void
HnswDistFilterFwht64Avx2(float *blk)
{
	const __m256 scale = _mm256_set1_ps(0.125f);
	const __m256 sign4 = _mm256_castsi256_ps(_mm256_setr_epi32(
		0, 0, 0, 0, (int) 0x80000000U, (int) 0x80000000U, (int) 0x80000000U, (int) 0x80000000U));
	const __m256 sign2 = _mm256_castsi256_ps(_mm256_setr_epi32(
		0, 0, (int) 0x80000000U, (int) 0x80000000U, 0, 0, (int) 0x80000000U, (int) 0x80000000U));
	const __m256 sign1 = _mm256_castsi256_ps(_mm256_setr_epi32(
		0, (int) 0x80000000U, 0, (int) 0x80000000U, 0, (int) 0x80000000U, 0, (int) 0x80000000U));
	__m256		r0 = _mm256_loadu_ps(blk + 0);
	__m256		r1 = _mm256_loadu_ps(blk + 8);
	__m256		r2 = _mm256_loadu_ps(blk + 16);
	__m256		r3 = _mm256_loadu_ps(blk + 24);
	__m256		r4 = _mm256_loadu_ps(blk + 32);
	__m256		r5 = _mm256_loadu_ps(blk + 40);
	__m256		r6 = _mm256_loadu_ps(blk + 48);
	__m256		r7 = _mm256_loadu_ps(blk + 56);
	__m256		t0, t1, t2, t3, t4, t5, t6, t7;

	t0 = _mm256_add_ps(r0, r4); t4 = _mm256_sub_ps(r0, r4);
	t1 = _mm256_add_ps(r1, r5); t5 = _mm256_sub_ps(r1, r5);
	t2 = _mm256_add_ps(r2, r6); t6 = _mm256_sub_ps(r2, r6);
	t3 = _mm256_add_ps(r3, r7); t7 = _mm256_sub_ps(r3, r7);

	r0 = _mm256_add_ps(t0, t2); r2 = _mm256_sub_ps(t0, t2);
	r1 = _mm256_add_ps(t1, t3); r3 = _mm256_sub_ps(t1, t3);
	r4 = _mm256_add_ps(t4, t6); r6 = _mm256_sub_ps(t4, t6);
	r5 = _mm256_add_ps(t5, t7); r7 = _mm256_sub_ps(t5, t7);

	t0 = _mm256_add_ps(r0, r1); t1 = _mm256_sub_ps(r0, r1);
	t2 = _mm256_add_ps(r2, r3); t3 = _mm256_sub_ps(r2, r3);
	t4 = _mm256_add_ps(r4, r5); t5 = _mm256_sub_ps(r4, r5);
	t6 = _mm256_add_ps(r6, r7); t7 = _mm256_sub_ps(r6, r7);

#define FWHT_INTRA8(r) \
	do { \
		__m256 _s4, _s2, _s1; \
		_s4 = _mm256_permute2f128_ps((r), (r), 0x01); \
		(r) = _mm256_add_ps(_s4, _mm256_xor_ps((r), sign4)); \
		_s2 = _mm256_permute_ps((r), 0x4E); \
		(r) = _mm256_add_ps(_s2, _mm256_xor_ps((r), sign2)); \
		_s1 = _mm256_permute_ps((r), 0xB1); \
		(r) = _mm256_mul_ps(_mm256_add_ps(_s1, _mm256_xor_ps((r), sign1)), scale); \
	} while (0)

	FWHT_INTRA8(t0); FWHT_INTRA8(t1); FWHT_INTRA8(t2); FWHT_INTRA8(t3);
	FWHT_INTRA8(t4); FWHT_INTRA8(t5); FWHT_INTRA8(t6); FWHT_INTRA8(t7);
#undef FWHT_INTRA8

	_mm256_storeu_ps(blk + 0, t0);
	_mm256_storeu_ps(blk + 8, t1);
	_mm256_storeu_ps(blk + 16, t2);
	_mm256_storeu_ps(blk + 24, t3);
	_mm256_storeu_ps(blk + 32, t4);
	_mm256_storeu_ps(blk + 40, t5);
	_mm256_storeu_ps(blk + 48, t6);
	_mm256_storeu_ps(blk + 56, t7);
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline void
HnswDistFilterRotateVecAvx2(int dim, const float *in, float *out, int nchunks)
{
	int			nblocks = nchunks << 1;
	int			padded = nchunks << 7;
	float		tmp[HNSW_DIST_FILTER_MAX_DIM];
	int			i;
	int			b;

	HnswDistFilterEnsureSigns();

	for (i = 0; i + 8 <= dim; i += 8)
	{
		__m256		v = _mm256_mul_ps(_mm256_loadu_ps(in + i),
									_mm256_loadu_ps(&hnsw_dist_filter_signs[0][i]));

		_mm256_storeu_ps(tmp + i, v);
	}
	for (; i < dim; i++)
		tmp[i] = in[i] * hnsw_dist_filter_signs[0][i];
	for (; i < padded; i++)
		tmp[i] = 0.0f;

	for (b = 0; b < nblocks; b++)
		HnswDistFilterFwht64Avx2(&tmp[b << 6]);

	for (b = 0; b < nblocks; b++)
	{
		int			k;

		for (k = 0; k < 64; k++)
			out[k * nblocks + b] = tmp[(b << 6) + k];
	}

	for (i = 0; i + 8 <= padded; i += 8)
	{
		__m256		v = _mm256_mul_ps(_mm256_loadu_ps(out + i),
									_mm256_loadu_ps(&hnsw_dist_filter_signs[1][i]));

		_mm256_storeu_ps(out + i, v);
	}

	for (b = 0; b < nblocks; b++)
		HnswDistFilterFwht64Avx2(&out[b << 6]);
}

static pg_noinline HNSW_DIST_FILTER_TARGET_AVX2 void
HnswDistFilterPrepareQueryAvx2(HnswDistFilterQuery *sq,
							   Oid dbOid, RelFileNumber relNode,
							   bool is_l2, bool is_halfvec,
							   const Vector *queryVec)
{
	int			dim;
	int			nchunks;
	int			nchunks1;
	int			padded;
	uint16		b1_bytes;
	uint16		lo2_bytes;
	bool		l1_has_b2;
	bool		l1_has_lo2;
	uint8		slot_lines;
	uint8		group_ways;
	uint32		wmask;
	float		q_in[HNSW_DIST_FILTER_MAX_DIM];
	const float *q_src;
	float		q_rot[HNSW_DIST_FILTER_MAX_DIM];
	__m256		vnorm = _mm256_setzero_ps();
	float		norm2 = 0.0f;
	__m256		vmax;
	__m256		abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
	float		absmax;
	float		inv_scale;
	__m256		vinv;
	__m256i		vmin_i = _mm256_set1_epi32(-127);
	__m256i		vmax_i = _mm256_set1_epi32(127);
	__m256i		vcq = _mm256_setzero_si256();
	int32		cq = 0;
	int			i;
	float		tmpf[8];
	int32		tmpi[8];

	sq->active = false;
	if (!hnsw_enable_dist_filter || !hnsw_dist_filter_cpu_ok ||
		hnsw_dist_filter_tags == NULL || hnsw_dist_filter_arena == NULL ||
		hnsw_dist_filter_buckets == 0 || queryVec == NULL)
		return;

	dim = queryVec->dim;
	if (dim < HNSW_DIST_FILTER_MIN_DIM || dim > HNSW_DIST_FILTER_MAX_DIM)
		return;

	if (unlikely(is_halfvec))
	{
		const half *hx = ((const HalfVector *) queryVec)->x;

		for (i = 0; i + 8 <= dim; i += 8)
		{
			__m256		v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (hx + i)));

			_mm256_storeu_ps(q_in + i, v);
			vnorm = _mm256_fmadd_ps(v, v, vnorm);
		}
		_mm256_storeu_ps(tmpf, vnorm);
		for (int k = 0; k < 8; k++)
			norm2 += tmpf[k];
		for (; i < dim; i++)
		{
			float		v = HalfToFloat4(hx[i]);

			q_in[i] = v;
			norm2 += v * v;
		}
		q_src = q_in;
	}
	else
	{
		for (i = 0; i + 8 <= dim; i += 8)
		{
			__m256		v = _mm256_loadu_ps(queryVec->x + i);

			vnorm = _mm256_fmadd_ps(v, v, vnorm);
		}
		_mm256_storeu_ps(tmpf, vnorm);
		for (int k = 0; k < 8; k++)
			norm2 += tmpf[k];
		for (; i < dim; i++)
		{
			float		v = queryVec->x[i];

			norm2 += v * v;
		}
		q_src = queryVec->x;
	}
	if (unlikely(norm2 <= 1e-20f))
		return;

	sq->dim = (uint16) dim;
	sq->filter_mode = (HnswDistFilterMode) hnsw_dist_filter_mode;
	sq->ops = HnswDistFilterOpsGet(sq->filter_mode);
	sq->dbOid = dbOid;
	sq->relNode = relNode;
	sq->rel_hash = HnswDistFilterRelHash(dbOid, relNode);
	sq->is_l2 = is_l2;
	sq->is_halfvec = is_halfvec;
	sq->norm2_q = norm2;
	sq->inv_norm2_q = 1.0f / norm2;
	sq->ks = HNSW_DIST_FILTER_SIGMA_K;
	sq->ks2 = HNSW_DIST_FILTER_SIGMA_K * HNSW_DIST_FILTER_SIGMA_K;
	sq->ks2_norm2_q = sq->ks2 * norm2;
	sq->sp_curr_epoch = 0;
	for (int e = 0; e < HNSW_SPECTRAL_MAX_EPOCHS; e++)
		sq->sp_epochs[e].valid = false;

	if (sq->filter_mode != HNSW_DF_MODE_BITPLANE)
	{
		if (sq->ops != NULL)
			sq->ops->prepare_query(sq, q_src);
		return;
	}
	nchunks = (dim + 127) >> 7;
	nchunks1 = (nchunks + 1) >> 1;
	padded = nchunks << 7;
	HnswDistFilterRotateVecAvx2(dim, q_src, q_rot, nchunks);

	vmax = _mm256_setzero_ps();
	for (i = 0; i < padded; i += 8)
	{
		__m256		v = _mm256_and_ps(_mm256_loadu_ps(q_rot + i), abs_mask);

		vmax = _mm256_max_ps(vmax, v);
	}
	_mm256_storeu_ps(tmpf, vmax);
	absmax = tmpf[0];
	for (int k = 1; k < 8; k++)
	{
		if (tmpf[k] > absmax)
			absmax = tmpf[k];
	}
	if (unlikely(absmax <= 1e-20f))
		return;

	/*
	 * Dimension-Inverse Three-Regime Two-Tier Split Bit-Plane Budgeting:
	 *
	 * - dim <= 512 (Regime A: 256d..512d):
	 *     Single-tier 4-bit in L1 [64B Hdr | b3 | b2 | lo2] (192B-320B = 3..5 lines).
	 * - 513 <= dim <= 2048 (Regime B: 640d..2048d, e.g. 768d, 960d, 1024d, 1536d):
	 *     Tier L1 (Base)       = 2-bit [64B Hdr | b3 | b2]  (256B-576B = 4..9 lines)
	 *     Tier L2 (Refinement) = +2-bit [64B Hdr | lo2]     (identical 4..9 lines -> 4-bit total)
	 * - dim > 2048 (Regime C: 2049d..4096d, e.g. 2560d, 3072d, 3584d, 4096d):
	 *     Tier L1 (Base)       = 1-bit [64B Hdr | b3]       (384B-576B = 6..9 lines)
	 *     Tier L2 (Refinement) = +1-bit [64B Hdr | b2]      (identical 6..9 lines -> 2-bit total)
	 *
	 * Groups are stamped by slab class (slot_lines) only, so different dimensions
	 * with matching slot_lines (e.g. 384d 4-bit, 768d 2-bit, 1536d 1-bit, or
	 * 512d 4-bit and 960d/1024d 2-bit) share the exact same groups seamlessly.
	 */
	b1_bytes = (uint16) (nchunks1 * 32);
	lo2_bytes = (uint16) (nchunks * 32);
	l1_has_lo2 = (dim <= 512);
	l1_has_b2 = (dim <= 2048);
	if (l1_has_lo2)
		slot_lines = (uint8) ((64 + 2 * (int) b1_bytes + (int) lo2_bytes + 63) >> 6);
	else if (l1_has_b2)
		slot_lines = (uint8) ((64 + 2 * (int) b1_bytes + 63) >> 6);
	else
		slot_lines = (uint8) ((64 + (int) b1_bytes + 63) >> 6);
	group_ways = (uint8) Min((uint32) HNSW_DIST_FILTER_WAYS,
							 HNSW_DIST_FILTER_GROUP_LINES / (uint32) slot_lines);

	sq->dim = (uint16) dim;
	sq->nchunks = (uint16) nchunks;
	sq->nchunks1 = (uint16) nchunks1;
	sq->b1_bytes = b1_bytes;
	sq->lo2_bytes = lo2_bytes;
	sq->b1_lines = (uint8) (((int) b1_bytes + 63) >> 6);
	sq->lo2_lines = (uint8) (((int) lo2_bytes + 63) >> 6);
	sq->l1_has_b2 = l1_has_b2;
	sq->l1_has_lo2 = l1_has_lo2;
	sq->is_halfvec = is_halfvec;
	sq->slot_lines = slot_lines;
	sq->group_ways = group_ways;
	sq->mode_stamp = (uint32) slot_lines;
	wmask = (group_ways >= HNSW_DIST_FILTER_WAYS)
		? ((1U << HNSW_DIST_FILTER_WAYS) - 1U)
		: ((1U << group_ways) - 1U);
	sq->way_mask0 = (uint8) (wmask & 0xFFU);
	sq->way_mask1 = (uint8) ((wmask >> 8) & 0xFFU);
	sq->way_mask2 = (uint8) ((wmask >> 16) & 0xFFU);
	sq->is_l2 = is_l2;
	sq->dbOid = dbOid;
	sq->relNode = relNode;
	sq->rel_hash = HnswDistFilterRelHash(dbOid, relNode);
	sq->norm2_q = norm2;
	sq->inv_norm2_q = 1.0f / norm2;
	sq->q_scale = absmax / 127.0f;
	sq->ks = HNSW_DIST_FILTER_SIGMA_K;
	sq->ks2 = HNSW_DIST_FILTER_SIGMA_K * HNSW_DIST_FILTER_SIGMA_K;
	sq->ks2_norm2_q = sq->ks2 * norm2;

	inv_scale = 127.0f / absmax;
	vinv = _mm256_set1_ps(inv_scale);

	for (i = 0; i < padded; i += 32)
	{
		__m256i		q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(q_rot + i + 0), vinv));
		__m256i		q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(q_rot + i + 8), vinv));
		__m256i		q2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(q_rot + i + 16), vinv));
		__m256i		q3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(q_rot + i + 24), vinv));
		__m256i		s01;
		__m256i		s23;
		__m256i		packed16_lo;
		__m256i		packed16_hi;
		__m256i		packed8;
		const __m256i idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
		__m256i		ordered;

		q0 = _mm256_min_epi32(_mm256_max_epi32(q0, vmin_i), vmax_i);
		q1 = _mm256_min_epi32(_mm256_max_epi32(q1, vmin_i), vmax_i);
		q2 = _mm256_min_epi32(_mm256_max_epi32(q2, vmin_i), vmax_i);
		q3 = _mm256_min_epi32(_mm256_max_epi32(q3, vmin_i), vmax_i);

		s01 = _mm256_add_epi32(q0, q1);
		s23 = _mm256_add_epi32(q2, q3);
		vcq = _mm256_add_epi32(vcq, _mm256_add_epi32(s01, s23));

		packed16_lo = _mm256_packs_epi32(q0, q1);
		packed16_hi = _mm256_packs_epi32(q2, q3);
		packed8 = _mm256_packs_epi16(packed16_lo, packed16_hi);
		ordered = _mm256_permutevar8x32_epi32(packed8, idx);
		_mm256_storeu_si256((__m256i *) (sq->q_i8 + i), ordered);
	}

	_mm256_storeu_si256((__m256i *) tmpi, vcq);
	for (int k = 0; k < 8; k++)
		cq += tmpi[k];

	if (padded < (int) sq->nchunks1 * 256)
		memset(sq->q_i8 + padded, 0, (Size) ((int) sq->nchunks1 * 256 - padded));

	sq->C_q = cq;
	sq->six_C_q = 6 * cq;
	sq->active = true;
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline __m256i
HnswDistFilterQuant32Avx2(const float *p, __m256 vinvd, __m256 *vip, __m256 *vn2,
						  __m256 *vip_hi, __m256 *vn2_hi, __m256 *vip_b3)
{
	const __m256 vhalf8 = _mm256_set1_ps(8.0f);
	const __m256 vhalf75 = _mm256_set1_ps(7.5f);
	const __m256 vzero = _mm256_setzero_ps();
	const __m256 v15 = _mm256_set1_ps(15.0f);
	const __m256i vsix = _mm256_set1_epi32(6);
	const __m256i vone_i = _mm256_set1_epi32(1);
	const __m256i idx_perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
	__m256		f0 = _mm256_min_ps(_mm256_max_ps(_mm256_floor_ps(_mm256_fmadd_ps(_mm256_loadu_ps(p + 0), vinvd, vhalf8)), vzero), v15);
	__m256		f1 = _mm256_min_ps(_mm256_max_ps(_mm256_floor_ps(_mm256_fmadd_ps(_mm256_loadu_ps(p + 8), vinvd, vhalf8)), vzero), v15);
	__m256		f2 = _mm256_min_ps(_mm256_max_ps(_mm256_floor_ps(_mm256_fmadd_ps(_mm256_loadu_ps(p + 16), vinvd, vhalf8)), vzero), v15);
	__m256		f3 = _mm256_min_ps(_mm256_max_ps(_mm256_floor_ps(_mm256_fmadd_ps(_mm256_loadu_ps(p + 24), vinvd, vhalf8)), vzero), v15);
	__m256i		u0 = _mm256_cvttps_epi32(f0);
	__m256i		u1 = _mm256_cvttps_epi32(f1);
	__m256i		u2 = _mm256_cvttps_epi32(f2);
	__m256i		u3 = _mm256_cvttps_epi32(f3);

#define ACC_Q8(f, u, xptr) \
	do { \
		__m256 _xp = _mm256_loadu_ps(xptr); \
		__m256 _xh = _mm256_sub_ps((f), vhalf75); \
		__m256i _hi = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_srli_epi32((u), 2), 2), vsix); \
		__m256 _xhi = _mm256_cvtepi32_ps(_hi); \
		__m256i _b3i = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_srli_epi32((u), 3), 1), vone_i); \
		__m256 _xb3 = _mm256_cvtepi32_ps(_b3i); \
		*vip = _mm256_fmadd_ps(_xp, _xh, *vip); \
		*vn2 = _mm256_fmadd_ps(_xh, _xh, *vn2); \
		*vip_hi = _mm256_fmadd_ps(_xp, _xhi, *vip_hi); \
		*vn2_hi = _mm256_fmadd_ps(_xhi, _xhi, *vn2_hi); \
		*vip_b3 = _mm256_fmadd_ps(_xp, _xb3, *vip_b3); \
	} while (0)

	ACC_Q8(f0, u0, p + 0);
	ACC_Q8(f1, u1, p + 8);
	ACC_Q8(f2, u2, p + 16);
	ACC_Q8(f3, u3, p + 24);
#undef ACC_Q8

	return _mm256_permutevar8x32_epi32(
		_mm256_packus_epi16(_mm256_packs_epi32(u0, u1),
							_mm256_packs_epi32(u2, u3)), idx_perm);
}

static inline int
HnswDistFilterClockSelectVictim(uint32 bucket, uint32 group_ways)
{
	pg_atomic_uint32 *clk = &hnsw_dist_filter_clock[bucket];
	uint32		cur = pg_atomic_read_u32(clk);
	uint32		way_mask = (group_ways >= HNSW_DIST_FILTER_WAYS)
		? ((1U << HNSW_DIST_FILTER_WAYS) - 1U)
		: ((1U << group_ways) - 1U);

	for (int attempt = 0; attempt < 4; attempt++)
	{
		uint32		hand = (cur >> 24) & 31U;
		uint32		refs = cur & way_mask;
		uint32		clear_acc = 0;
		uint32		victim = 0;
		uint32		next_hand;
		uint32		desired;

		if (hand >= group_ways)
			hand = 0;
		for (uint32 step = 0; step < group_ways; step++)
		{
			uint32		w = hand + step;
			uint32		bit;

			if (w >= group_ways)
				w -= group_ways;
			bit = 1U << w;
			if (((refs & ~clear_acc) & bit) == 0)
			{
				victim = w;
				goto found_victim;
			}
			clear_acc |= bit;
		}
		victim = hand;

found_victim:
		next_hand = victim + 1U;
		if (next_hand >= group_ways)
			next_hand = 0;
		desired = ((refs & ~clear_acc) | (1U << victim)) | (next_hand << 24);
		if (pg_atomic_compare_exchange_u32(clk, &cur, desired))
			return (int) victim;
	}
	return (int) (((cur >> 24) & 31U) % group_ways);
}

static inline bool
HnswDistFilterEnsureBucketMode(const HnswDistFilterQuery *sq, uint32 b)
{
	uint32		cur_mode = pg_atomic_read_u32(&hnsw_dist_filter_group_mode[b]);
	uint32		clk;
	uint32		refs;

	if (likely(cur_mode == sq->mode_stamp))
		return true;
	if (cur_mode == UINT32_MAX)
		return false;
	if (cur_mode == 0)
	{
		if (pg_atomic_compare_exchange_u32(&hnsw_dist_filter_group_mode[b],
										   &cur_mode, sq->mode_stamp))
			return true;
		return (cur_mode == sq->mode_stamp);
	}

	/*
	 * Cold-only re-slabbing: never wipe an active group of another slab class
	 * while it still holds referenced (hot) slots; decay one ref bit instead.
	 */
	clk = pg_atomic_read_u32(&hnsw_dist_filter_clock[b]);
	refs = clk & ((1U << HNSW_DIST_FILTER_WAYS) - 1U);
	if (refs != 0)
	{
		uint32		low_bit = refs & (uint32) (-(int32) refs);

		(void) pg_atomic_fetch_and_u32(&hnsw_dist_filter_clock[b], ~low_bit);
		return false;
	}

	if (!pg_atomic_compare_exchange_u32(&hnsw_dist_filter_group_mode[b],
										&cur_mode, UINT32_MAX))
		return (cur_mode == sq->mode_stamp);

	for (int w = 0; w < HNSW_DIST_FILTER_WAYS; w++)
		__atomic_store_n(&hnsw_dist_filter_tags[b].fp[w], 0, __ATOMIC_RELEASE);
	pg_atomic_write_u32(&hnsw_dist_filter_clock[b], 0);
	for (uint32 w = 0; w < sq->group_ways; w++)
	{
		HnswDistFilterSlot *s = HnswDistFilterGetSlot(sq, (int32) ((b << 5) | w));

		memset(&s->hdr, 0, sizeof(HnswDistFilterSlotHeader));
	}
	pg_write_barrier();
	pg_atomic_write_u32(&hnsw_dist_filter_group_mode[b], sq->mode_stamp);
	return true;
}

static pg_noinline HNSW_DIST_FILTER_TARGET_AVX2 void
HnswDistFilterInsertAvx2(const HnswDistFilterQuery *sq,
						 BlockNumber blkno, OffsetNumber offno,
						 void *entry_ptr, uint64 opt_ver,
						 bool opt_validate, uint8 tier,
						 const void *x_vec)
{
	uint64		cur_gen;
	uint64		h_l1;
	uint64		h;
	uint64		tag;
	uint16		target_dim;
	uint32		b1;
	uint32		b2;
	uint32		target_b = 0;
	uint32		nways;
	uint64	   *fp1;
	uint64	   *fp2;
	int			victim = -1;
	int			free1 = 0;
	int			free2 = 0;
	int			first_empty1 = -1;
	int			first_empty2 = -1;
	int			l2_victim1 = -1;
	int			l2_victim2 = -1;
	int			dim;
	int			nchunks;
	int			padded;
	float		x_copy[HNSW_DIST_FILTER_MAX_DIM];
	float		x_rot[HNSW_DIST_FILTER_MAX_DIM];
	float		norm2 = 0.0f;
	float		sigma;
	float		inv_delta;
	float		raw_ip = 0.0f;
	float		norm2_x2 = 0.0f;
	float		raw_ip_hi = 0.0f;
	float		norm2_hi = 0.0f;
	float		raw_ip_b3 = 0.0f;
	float		c = 0.5f;
	float		c_hi;
	float		c_b3;
	HnswDistFilterSlot *slot;
	HnswDistFilterSlotHeader *hdr;
	uint64		seq;
	uint8		b3_local[HNSW_DIST_FILTER_BIT_BYTES];
	uint8		b2_local[HNSW_DIST_FILTER_BIT_BYTES];
	uint8		lo_local[HNSW_DIST_FILTER_STAGE_BYTES];
	__m256		vnorm = _mm256_setzero_ps();
	float		tmpf[8];
	int			i;
	int			g;
	bool		ok1;
	bool		ok2;

	bool		is_l2_tier = (tier > 0);

	if (unlikely(!sq->active || hnsw_dist_filter_tags == NULL ||
				 hnsw_dist_filter_arena == NULL || hnsw_dist_filter_blk_gen == NULL ||
				 hnsw_dist_filter_buckets == 0 ||
				 (tier > 0 && sq->filter_mode != HNSW_DF_MODE_BITPLANE &&
				  sq->filter_mode != HNSW_DF_MODE_SPECTRAL_SPLIT) ||
				 (tier > 1 && sq->filter_mode != HNSW_DF_MODE_SPECTRAL_SPLIT) ||
				 (opt_validate && entry_ptr == NULL)))
		return;

	cur_gen = HnswDistFilterReadBlkGen(sq->rel_hash, blkno);
	if (unlikely((cur_gen & UINT64CONST(0xFFFF)) != 0))
		return;

	h_l1 = HnswDistFilterKeyHashFromTid48(sq->rel_hash, ((uint64) blkno << 16) | (uint64) offno);
	h = HnswDistFilterTierHashFromL1(h_l1, tier);
	target_dim = sq->dim | HnswDistFilterTierFlag(tier);
	b1 = HnswDistFilterBucketIdx((uint32) h, hnsw_dist_filter_buckets);
	b2 = HnswDistFilterBucketIdx((uint32) (h >> 32), hnsw_dist_filter_buckets);
	ok1 = (pg_atomic_read_u32(&hnsw_dist_filter_group_mode[b1]) == sq->mode_stamp);
	ok2 = (b2 != b1) && (pg_atomic_read_u32(&hnsw_dist_filter_group_mode[b2]) == sq->mode_stamp);
	if (!ok1 && !ok2)
	{
		ok1 = HnswDistFilterEnsureBucketMode(sq, b1);
		if (!ok1 && b2 != b1)
			ok2 = HnswDistFilterEnsureBucketMode(sq, b2);
		if (!ok1 && !ok2)
			return;
	}
	if (!ok1)
		b1 = b2;
	else if (!ok2)
		b2 = b1;

	tag = HnswDistFilterTag64FromHash(h, 0);
	nways = sq->group_ways;
	fp1 = hnsw_dist_filter_tags[b1].fp;
	fp2 = hnsw_dist_filter_tags[b2].fp;

	for (uint32 w = 0; w < nways; w++)
	{
		if (fp1[w] == tag)
		{
			HnswDistFilterSlot *cand = HnswDistFilterGetSlot(sq, (int32) ((b1 << 5) | w));

			if (cand->hdr.dbOid == sq->dbOid && cand->hdr.relNode == sq->relNode &&
				cand->hdr.blkno == blkno && cand->hdr.offno == offno &&
				cand->hdr.dim == target_dim && cand->hdr.blk_gen == cur_gen)
				return;
			target_b = b1;
			victim = (int) w;
			break;
		}
		if (fp1[w] == 0)
		{
			if (first_empty1 < 0)
				first_empty1 = (int) w;
			free1++;
		}
	}
	if (victim < 0 && b2 != b1)
	{
		for (uint32 w = 0; w < nways; w++)
		{
			if (fp2[w] == tag)
			{
				HnswDistFilterSlot *cand = HnswDistFilterGetSlot(sq, (int32) ((b2 << 5) | w));

				if (cand->hdr.dbOid == sq->dbOid && cand->hdr.relNode == sq->relNode &&
					cand->hdr.blkno == blkno && cand->hdr.offno == offno &&
					cand->hdr.dim == target_dim && cand->hdr.blk_gen == cur_gen)
					return;
				target_b = b2;
				victim = (int) w;
				break;
			}
			if (fp2[w] == 0)
			{
				if (first_empty2 < 0)
					first_empty2 = (int) w;
				free2++;
			}
		}
	}

	if (victim >= 0)
	{
		/* Refresh existing stale or colliding slot in place. */
	}
	else if (free1 > 0 || free2 > 0)
	{
		if (free1 >= free2)
		{
			target_b = b1;
			victim = first_empty1;
		}
		else
		{
			target_b = b2;
			victim = first_empty2;
		}
	}
	else
	{
		for (uint32 w = 0; w < nways; w++)
		{
			HnswDistFilterSlot *cand = HnswDistFilterGetSlot(sq, (int32) ((b1 << 5) | w));

			if (cand->hdr.dbOid == sq->dbOid && cand->hdr.relNode == sq->relNode &&
				cand->hdr.blkno == blkno && cand->hdr.offno == offno &&
				cand->hdr.dim == target_dim)
			{
				target_b = b1;
				victim = (int) w;
				break;
			}
			if (l2_victim1 < 0 && (cand->hdr.dim & HNSW_DIST_FILTER_TIER_MASK) != 0)
				l2_victim1 = (int) w;
		}
		if (victim < 0 && b2 != b1)
		{
			for (uint32 w = 0; w < nways; w++)
			{
				HnswDistFilterSlot *cand = HnswDistFilterGetSlot(sq, (int32) ((b2 << 5) | w));

				if (cand->hdr.dbOid == sq->dbOid && cand->hdr.relNode == sq->relNode &&
					cand->hdr.blkno == blkno && cand->hdr.offno == offno &&
					cand->hdr.dim == target_dim)
				{
					target_b = b2;
					victim = (int) w;
					break;
				}
				if (l2_victim2 < 0 && (cand->hdr.dim & HNSW_DIST_FILTER_TIER_MASK) != 0)
					l2_victim2 = (int) w;
			}
		}
		if (victim < 0)
		{
			static uint32 miss_ctr = 0;
			uint32		m = miss_ctr++;

			if ((m & 7U) != 0)
				return;

			/*
			 * Under OOM pressure (both candidate groups full), Tier L2
			 * refinement slots never evict Tier L1 base slots; they only
			 * recycle existing Tier L2 slots. Conversely, Tier L1 base
			 * insertions evict Tier L2 slots first before sweeping CLOCK.
			 */
			if (is_l2_tier)
			{
				if (l2_victim1 >= 0)
				{
					target_b = b1;
					victim = l2_victim1;
				}
				else if (l2_victim2 >= 0)
				{
					target_b = b2;
					victim = l2_victim2;
				}
				else
					return;
			}
			else if (l2_victim1 >= 0)
			{
				target_b = b1;
				victim = l2_victim1;
			}
			else if (l2_victim2 >= 0)
			{
				target_b = b2;
				victim = l2_victim2;
			}
			else
			{
				target_b = (b2 != b1 && ((m >> 3) & 1U) != 0) ? b2 : b1;
				victim = HnswDistFilterClockSelectVictim(target_b, nways);
			}
		}
	}

	dim = (int) sq->dim;
	if (unlikely(sq->is_halfvec))
	{
		const half *xh = (const half *) x_vec;

		for (i = 0; i + 8 <= dim; i += 8)
		{
			__m256		v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (xh + i)));

			_mm256_storeu_ps(x_copy + i, v);
			vnorm = _mm256_fmadd_ps(v, v, vnorm);
		}
		_mm256_storeu_ps(tmpf, vnorm);
		for (int k = 0; k < 8; k++)
			norm2 += tmpf[k];
		for (; i < dim; i++)
		{
			float		v = HalfToFloat4(xh[i]);

			x_copy[i] = v;
			norm2 += v * v;
		}
	}
	else
	{
		const float *xf = (const float *) x_vec;

		for (i = 0; i + 8 <= dim; i += 8)
		{
			__m256		v = _mm256_loadu_ps(xf + i);

			_mm256_storeu_ps(x_copy + i, v);
			vnorm = _mm256_fmadd_ps(v, v, vnorm);
		}
		_mm256_storeu_ps(tmpf, vnorm);
		for (int k = 0; k < 8; k++)
			norm2 += tmpf[k];
		for (; i < dim; i++)
		{
			float		v = xf[i];

			x_copy[i] = v;
			norm2 += v * v;
		}
	}
	if (unlikely((opt_validate && !calico_optimistic_validate(entry_ptr, opt_ver)) ||
				 HnswDistFilterReadBlkGen(sq->rel_hash, blkno) != cur_gen))
		return;
	if (unlikely(norm2 <= 1e-20f))
		return;

	if (sq->filter_mode != HNSW_DF_MODE_BITPLANE)
	{
		bool		enc_ok = false;

		slot = HnswDistFilterGetSlot(sq, (int32) ((target_b << 5) | (uint32) victim));
		hdr = &slot->hdr;
		seq = pg_atomic_read_u64(&hdr->seq);
		if ((seq & 1ULL) != 0)
			return;
		if (!pg_atomic_compare_exchange_u64(&hdr->seq, &seq, seq + 1ULL))
			return;

		hdr->dbOid = sq->dbOid;
		hdr->relNode = sq->relNode;
		hdr->blkno = blkno;
		hdr->offno = offno;
		hdr->dim = target_dim;
		hdr->blk_gen = cur_gen;

		enc_ok = (sq->ops != NULL && sq->ops->encode_slot != NULL)
			? sq->ops->encode_slot(sq, x_copy, norm2, slot, tier)
			: false;
		if (likely(enc_ok))
		{
			pg_write_barrier();
			__atomic_store_n(&hnsw_dist_filter_tags[target_b].fp[victim], tag, __ATOMIC_RELEASE);
			pg_write_barrier();
			pg_atomic_write_u64(&hdr->seq, seq + 2ULL);
			(void) pg_atomic_fetch_or_u32(&hnsw_dist_filter_clock[target_b], 1U << (uint32) victim);
		}
		else
		{
			hdr->blkno = InvalidBlockNumber;
			pg_write_barrier();
			pg_atomic_write_u64(&hdr->seq, seq + 2ULL);
		}
		return;
	}

	nchunks = (int) sq->nchunks;
	padded = nchunks << 7;
	HnswDistFilterRotateVecAvx2(dim, x_copy, x_rot, nchunks);

	sigma = sqrtf(norm2 / (float) padded);
	inv_delta = 1.0f / (sigma * 0.30f); /* +-2.4*sigma optimal nested quantizer */

	{
		__m256		vinvd = _mm256_set1_ps(inv_delta);
		__m256		vip = _mm256_setzero_ps();
		__m256		vn2 = _mm256_setzero_ps();
		__m256		vip_hi = _mm256_setzero_ps();
		__m256		vn2_hi = _mm256_setzero_ps();
		__m256		vip_b3 = _mm256_setzero_ps();
		const __m256i mask_03 = _mm256_set1_epi8(0x03);
		const __m256i mask_01 = _mm256_set1_epi8(0x01);

		for (g = 0; g < nchunks; g += 2)
		{
			const float *p = x_rot + (g << 7);
			__m256i		u0 = HnswDistFilterQuant32Avx2(p + 0, vinvd, &vip, &vn2, &vip_hi, &vn2_hi, &vip_b3);
			__m256i		u1 = HnswDistFilterQuant32Avx2(p + 32, vinvd, &vip, &vn2, &vip_hi, &vn2_hi, &vip_b3);
			__m256i		u2 = HnswDistFilterQuant32Avx2(p + 64, vinvd, &vip, &vn2, &vip_hi, &vn2_hi, &vip_b3);
			__m256i		u3 = HnswDistFilterQuant32Avx2(p + 96, vinvd, &vip, &vn2, &vip_hi, &vn2_hi, &vip_b3);
			__m256i		u4 = _mm256_setzero_si256();
			__m256i		u5 = _mm256_setzero_si256();
			__m256i		u6 = _mm256_setzero_si256();
			__m256i		u7 = _mm256_setzero_si256();
			__m256i		p3;
			__m256i		p2;

			if ((sq->l1_has_lo2 && !is_l2_tier) || (sq->l1_has_b2 && !sq->l1_has_lo2 && is_l2_tier))
			{
				__m256i		lp0 = _mm256_or_si256(
					_mm256_or_si256(_mm256_and_si256(u0, mask_03),
									_mm256_slli_epi16(_mm256_and_si256(u1, mask_03), 2)),
					_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(u2, mask_03), 4),
									_mm256_slli_epi16(_mm256_and_si256(u3, mask_03), 6)));

				_mm256_storeu_si256((__m256i *) (lo_local + (g << 5)), lp0);
			}
			if (g + 1 < nchunks)
			{
				const float *p_hi = p + 128;

				u4 = HnswDistFilterQuant32Avx2(p_hi + 0, vinvd, &vip, &vn2, &vip_hi, &vn2_hi, &vip_b3);
				u5 = HnswDistFilterQuant32Avx2(p_hi + 32, vinvd, &vip, &vn2, &vip_hi, &vn2_hi, &vip_b3);
				u6 = HnswDistFilterQuant32Avx2(p_hi + 64, vinvd, &vip, &vn2, &vip_hi, &vn2_hi, &vip_b3);
				u7 = HnswDistFilterQuant32Avx2(p_hi + 96, vinvd, &vip, &vn2, &vip_hi, &vn2_hi, &vip_b3);
				if ((sq->l1_has_lo2 && !is_l2_tier) || (sq->l1_has_b2 && !sq->l1_has_lo2 && is_l2_tier))
				{
					__m256i		lp1 = _mm256_or_si256(
						_mm256_or_si256(_mm256_and_si256(u4, mask_03),
										_mm256_slli_epi16(_mm256_and_si256(u5, mask_03), 2)),
						_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(u6, mask_03), 4),
										_mm256_slli_epi16(_mm256_and_si256(u7, mask_03), 6)));

					_mm256_storeu_si256((__m256i *) (lo_local + ((g + 1) << 5)), lp1);
				}
			}

#define PACK_BIT_PLANE(sh) \
	_mm256_or_si256( \
		_mm256_or_si256( \
			_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(u0, (sh)), mask_01), \
							_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(u1, (sh)), mask_01), 1)), \
			_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(u2, (sh)), mask_01), 2), \
							_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(u3, (sh)), mask_01), 3))), \
		_mm256_or_si256( \
			_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(u4, (sh)), mask_01), 4), \
							_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(u5, (sh)), mask_01), 5)), \
			_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(u6, (sh)), mask_01), 6), \
							_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(u7, (sh)), mask_01), 7))))

			if (!is_l2_tier)
			{
				p3 = PACK_BIT_PLANE(3);
				_mm256_storeu_si256((__m256i *) (b3_local + ((g >> 1) << 5)), p3);
				if (sq->l1_has_b2)
				{
					p2 = PACK_BIT_PLANE(2);
					_mm256_storeu_si256((__m256i *) (b2_local + ((g >> 1) << 5)), p2);
				}
			}
			else if (!sq->l1_has_b2)
			{
				p2 = PACK_BIT_PLANE(2);
				_mm256_storeu_si256((__m256i *) (b2_local + ((g >> 1) << 5)), p2);
			}
#undef PACK_BIT_PLANE
		}
		if (sq->l1_has_b2)
		{
			_mm256_storeu_ps(tmpf, vip);
			for (int k = 0; k < 8; k++)
				raw_ip += tmpf[k];
			_mm256_storeu_ps(tmpf, vn2);
			for (int k = 0; k < 8; k++)
				norm2_x2 += tmpf[k];
		}
		_mm256_storeu_ps(tmpf, vip_hi);
		for (int k = 0; k < 8; k++)
			raw_ip_hi += tmpf[k];
		_mm256_storeu_ps(tmpf, vn2_hi);
		for (int k = 0; k < 8; k++)
			norm2_hi += tmpf[k];
		_mm256_storeu_ps(tmpf, vip_b3);
		for (int k = 0; k < 8; k++)
			raw_ip_b3 += tmpf[k];
	}

	if (unlikely(raw_ip_hi <= 1e-12f || norm2_hi <= 1.0f ||
				 raw_ip_b3 <= 1e-12f ||
				 (sq->l1_has_b2 && (raw_ip <= 1e-12f || norm2_x2 <= 1.0f))))
		return;

	c_hi = raw_ip_hi / sqrtf(norm2 * norm2_hi);
	c_b3 = raw_ip_b3 / sqrtf(norm2 * (float) padded);
	if (unlikely(c_hi <= 1e-6f || c_hi >= 0.999999f ||
				 c_b3 <= 1e-6f || c_b3 >= 0.999999f))
		return;
	if (sq->l1_has_b2)
	{
		c = raw_ip / sqrtf(norm2 * norm2_x2);
		if (unlikely(c <= 1e-6f || c >= 0.999999f))
			return;
	}

	slot = HnswDistFilterGetSlot(sq, (int32) ((target_b << 5) | (uint32) victim));
	hdr = &slot->hdr;
	seq = pg_atomic_read_u64(&hdr->seq);
	if ((seq & 1ULL) != 0)
		return;
	if (!pg_atomic_compare_exchange_u64(&hdr->seq, &seq, seq + 1ULL))
		return;

	hdr->dbOid = sq->dbOid;
	hdr->relNode = sq->relNode;
	hdr->blkno = blkno;
	hdr->offno = offno;
	hdr->dim = target_dim;
	hdr->blk_gen = cur_gen;
	hdr->half_norm2_x = 0.5f * norm2;
	hdr->inv_norm2_x = 1.0f / norm2;
	hdr->scale_x = sq->l1_has_b2 ? (norm2 / raw_ip) : 0.0f;
	hdr->err_coef_x = sq->l1_has_b2 ? (norm2 * (1.0f - c * c) / (c * c * (float) (padded - 1))) : 0.0f;
	hdr->scale_hi = norm2 / raw_ip_hi;
	hdr->err_coef_hi = norm2 * (1.0f - c_hi * c_hi) / (c_hi * c_hi * (float) (padded - 1));
	hdr->scale_b3 = norm2 / raw_ip_b3;
	hdr->err_coef_b3 = norm2 * (1.0f - c_b3 * c_b3) / (c_b3 * c_b3 * (float) (padded - 1));

	if (!is_l2_tier)
	{
		memcpy(slot->payload, b3_local, (Size) sq->b1_bytes);
		if (sq->l1_has_b2)
			memcpy(slot->payload + sq->b1_bytes, b2_local, (Size) sq->b1_bytes);
		if (sq->l1_has_lo2)
			memcpy(slot->payload + 2 * sq->b1_bytes, lo_local, (Size) sq->lo2_bytes);
	}
	else if (sq->l1_has_b2)
	{
		memcpy(slot->payload, lo_local, (Size) sq->lo2_bytes);
	}
	else
	{
		memcpy(slot->payload, b2_local, (Size) sq->b1_bytes);
	}

	pg_write_barrier();
	__atomic_store_n(&hnsw_dist_filter_tags[target_b].fp[victim], tag, __ATOMIC_RELEASE);
	pg_write_barrier();
	pg_atomic_write_u64(&hdr->seq, seq + 2ULL);
	(void) pg_atomic_fetch_or_u32(&hnsw_dist_filter_clock[target_b], 1U << (uint32) victim);
}

/* ============================================================================
 * Modular Distance Filter Backends:
 *   1. rabitq       (1-bit RaBitQ)
 *   2. rabitq_ssd   (0.5-bit subsampled RaBitQ-SSD)
 *   3. exrabitq_2b  (2-bit ExRaBitQ)
 *   4. exrabitq_4b  (4-bit ExRaBitQ)
 *   5. spectral_split (Robust Spectral-Split: r=32 int8 + 0.5b/1b residual)
 * ============================================================================ */

HNSW_DIST_FILTER_TARGET_AVX2
static inline void
HnswDistFilterSetSlotGeometry(HnswDistFilterQuery *sq, uint8 slot_lines)
{
	uint32		group_ways = Min((uint32) HNSW_DIST_FILTER_WAYS,
								 HNSW_DIST_FILTER_GROUP_LINES / (uint32) slot_lines);
	uint32		wmask;

	if (group_ways == 0)
		group_ways = 1;
	sq->slot_lines = slot_lines;
	sq->group_ways = (uint8) group_ways;
	sq->mode_stamp = ((uint32) sq->filter_mode << 16) | (uint32) slot_lines;
	wmask = (group_ways >= HNSW_DIST_FILTER_WAYS)
		? ((1U << HNSW_DIST_FILTER_WAYS) - 1U)
		: ((1U << group_ways) - 1U);
	sq->way_mask0 = (uint8) (wmask & 0xFFU);
	sq->way_mask1 = (uint8) ((wmask >> 8) & 0xFFU);
	sq->way_mask2 = (uint8) ((wmask >> 16) & 0xFFU);
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline bool
HnswDistFilterQuantizeI8Avx2(const float *vec, int sub_dim, int padded_i8,
							  int8 *out_i8, float *scale_out, int32 *cq_out)
{
	const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
	const __m256i vmin_i = _mm256_set1_epi32(-127);
	const __m256i vmax_i = _mm256_set1_epi32(127);
	const __m256i idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
	__m256		vmax = _mm256_setzero_ps();
	__m256i		vcq = _mm256_setzero_si256();
	float		tmpf[8];
	int32		tmpi[8];
	float		absmax;
	float		inv_scale;
	__m256		vinv;
	int32		cq = 0;
	int			i;

	for (i = 0; i + 8 <= sub_dim; i += 8)
	{
		__m256		v = _mm256_and_ps(_mm256_loadu_ps(vec + i), abs_mask);

		vmax = _mm256_max_ps(vmax, v);
	}
	_mm256_storeu_ps(tmpf, vmax);
	absmax = tmpf[0];
	for (int k = 1; k < 8; k++)
	{
		if (tmpf[k] > absmax)
			absmax = tmpf[k];
	}
	for (; i < sub_dim; i++)
	{
		float		av = fabsf(vec[i]);

		if (av > absmax)
			absmax = av;
	}
	if (unlikely(absmax <= 1e-20f))
		return false;

	*scale_out = absmax / 127.0f;
	inv_scale = 127.0f / absmax;
	vinv = _mm256_set1_ps(inv_scale);

	for (i = 0; i + 32 <= sub_dim; i += 32)
	{
		__m256i		q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(vec + i + 0), vinv));
		__m256i		q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(vec + i + 8), vinv));
		__m256i		q2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(vec + i + 16), vinv));
		__m256i		q3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(vec + i + 24), vinv));
		__m256i		packed8;
		__m256i		ordered;

		q0 = _mm256_min_epi32(_mm256_max_epi32(q0, vmin_i), vmax_i);
		q1 = _mm256_min_epi32(_mm256_max_epi32(q1, vmin_i), vmax_i);
		q2 = _mm256_min_epi32(_mm256_max_epi32(q2, vmin_i), vmax_i);
		q3 = _mm256_min_epi32(_mm256_max_epi32(q3, vmin_i), vmax_i);
		vcq = _mm256_add_epi32(vcq, _mm256_add_epi32(_mm256_add_epi32(q0, q1),
													 _mm256_add_epi32(q2, q3)));
		packed8 = _mm256_packs_epi16(_mm256_packs_epi32(q0, q1),
									 _mm256_packs_epi32(q2, q3));
		ordered = _mm256_permutevar8x32_epi32(packed8, idx);
		_mm256_storeu_si256((__m256i *) (out_i8 + i), ordered);
	}
	_mm256_storeu_si256((__m256i *) tmpi, vcq);
	for (int k = 0; k < 8; k++)
		cq += tmpi[k];

	for (; i < sub_dim; i++)
	{
		int32		qi = (int32) lrintf(vec[i] * inv_scale);

		if (qi < -127)
			qi = -127;
		else if (qi > 127)
			qi = 127;
		out_i8[i] = (int8) qi;
		cq += qi;
	}
	if (sub_dim < padded_i8)
		memset(out_i8 + sub_dim, 0, (Size) (padded_i8 - sub_dim));

	*cq_out = cq;
	return true;
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline void
HnswDistFilterPack1BitAvx2(const float *x_rot, int sub_dim, int plane_bytes,
						  uint8 *out_bits, float *raw_ip_out, float *norm2_sub_out)
{
	const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
	__m256		vip = _mm256_setzero_ps();
	__m256		vn2 = _mm256_setzero_ps();
	float		tmpf[8];
	float		raw_ip = 0.0f;
	float		norm2_sub = 0.0f;
	int			nchunks_sub = (sub_dim + 255) >> 8;
	int			c;

	memset(out_bits, 0, (Size) plane_bytes);

	for (c = 0; c < nchunks_sub; c++)
	{
		int			base = c << 8;
		int			rem = sub_dim - base;

		if (rem >= 256)
		{
			__m256i		bits_acc = _mm256_setzero_si256();

			for (int sl = 0; sl < 8; sl++)
			{
				const float *p = x_rot + base + (sl << 5);
				__m256		v0 = _mm256_loadu_ps(p + 0);
				__m256		v1 = _mm256_loadu_ps(p + 8);
				__m256		v2 = _mm256_loadu_ps(p + 16);
				__m256		v3 = _mm256_loadu_ps(p + 24);
				int			m0 = _mm256_movemask_ps(v0);
				int			m1 = _mm256_movemask_ps(v1);
				int			m2 = _mm256_movemask_ps(v2);
				int			m3 = _mm256_movemask_ps(v3);
				uint32		neg_mask = (uint32) m0 | ((uint32) m1 << 8) |
					((uint32) m2 << 16) | ((uint32) m3 << 24);
				uint32		pos_mask = ~neg_mask;
				uint8	   *dst = out_bits + (c << 5);

				vip = _mm256_add_ps(vip, _mm256_and_ps(v0, abs_mask));
				vip = _mm256_add_ps(vip, _mm256_and_ps(v1, abs_mask));
				vip = _mm256_add_ps(vip, _mm256_and_ps(v2, abs_mask));
				vip = _mm256_add_ps(vip, _mm256_and_ps(v3, abs_mask));
				vn2 = _mm256_fmadd_ps(v0, v0, vn2);
				vn2 = _mm256_fmadd_ps(v1, v1, vn2);
				vn2 = _mm256_fmadd_ps(v2, v2, vn2);
				vn2 = _mm256_fmadd_ps(v3, v3, vn2);

				for (int byte_i = 0; byte_i < 32; byte_i++)
				{
					uint8		bit_val = (uint8) ((pos_mask >> byte_i) & 1U);

					dst[byte_i] |= (uint8) (bit_val << sl);
				}
			}
			(void) bits_acc;
		}
		else
		{
			uint8	   *dst = out_bits + (c << 5);

			for (int k = 0; k < rem; k++)
			{
				float		v = x_rot[base + k];
				int			sl = k >> 5;
				int			byte_i = k & 31;

				raw_ip += fabsf(v);
				norm2_sub += v * v;
				if (v >= 0.0f)
					dst[byte_i] |= (uint8) (1U << sl);
			}
		}
	}

	_mm256_storeu_ps(tmpf, vip);
	for (int k = 0; k < 8; k++)
		raw_ip += tmpf[k];
	_mm256_storeu_ps(tmpf, vn2);
	for (int k = 0; k < 8; k++)
		norm2_sub += tmpf[k];

	*raw_ip_out = raw_ip;
	*norm2_sub_out = norm2_sub;
}

HNSW_DIST_FILTER_TARGET_AVX2
static void
HnswDistFilterPrefetchSingleTier(const HnswDistFilterQuery *sq, int32 slot_idx)
{
	const char *p = (const char *) HnswDistFilterGetSlot(sq, slot_idx) + 64;
	uint8		nlines = (uint8) (((int) sq->slot_lines > 1) ? (sq->slot_lines - 1) : 0);

	for (uint8 c = 0; c < nlines; c++)
		__builtin_prefetch(p + ((Size) c << 6), 0, 2);
}

/* --- RaBitQ 1-bit & RaBitQ-SSD 0.5-bit --- */

HNSW_DIST_FILTER_TARGET_AVX2
static void
HnswRabitqPrepareQueryAvx2(HnswDistFilterQuery *sq, const float *q_src)
{
	int			dim = (int) sq->dim;
	int			nchunks = (dim + 127) >> 7;
	int			padded = nchunks << 7;
	int			sub_dim = (sq->filter_mode == HNSW_DF_MODE_RABITQ_SSD) ? (padded >> 1) : padded;
	int			res_nchunks1 = (sub_dim + 255) >> 8;
	int			res_bytes = res_nchunks1 * 32;
	float		q_rot[HNSW_DIST_FILTER_MAX_DIM];
	uint8		slot_lines = (uint8) ((64 + res_bytes + 63) >> 6);

	HnswDistFilterRotateVecAvx2(dim, q_src, q_rot, nchunks);
	sq->nchunks = (uint16) nchunks;
	sq->nchunks1 = (uint16) ((nchunks + 1) >> 1);
	sq->sub_dim = (uint16) sub_dim;
	sq->res_nchunks1 = (uint16) res_nchunks1;
	sq->res_bytes = (uint16) res_bytes;
	HnswDistFilterSetSlotGeometry(sq, slot_lines);

	if (!HnswDistFilterQuantizeI8Avx2(q_rot, sub_dim, res_nchunks1 * 256,
									  sq->q_i8, &sq->q_scale, &sq->C_q))
		return;
	sq->active = true;
}

HNSW_DIST_FILTER_TARGET_AVX2
static bool
HnswRabitqEncodeSlotAvx2(const HnswDistFilterQuery *sq, const float *x_src,
						 float norm2, HnswDistFilterSlot *slot, uint8 tier)
{
	float		x_rot[HNSW_DIST_FILTER_MAX_DIM];
	float		raw_ip = 0.0f;
	float		norm2_sub = 0.0f;
	float		c_sub;
	float		eff_c2;
	int			sub_dim = (int) sq->sub_dim;
	int			padded = (int) sq->nchunks << 7;
	HnswDistFilterSlotHeader *hdr = &slot->hdr;

	(void) tier;
	HnswDistFilterRotateVecAvx2((int) sq->dim, x_src, x_rot, (int) sq->nchunks);
	HnswDistFilterPack1BitAvx2(x_rot, sub_dim, (int) sq->res_bytes,
							   slot->payload, &raw_ip, &norm2_sub);
	if (unlikely(raw_ip <= 1e-12f || norm2_sub <= 1e-20f))
		return false;

	c_sub = raw_ip / sqrtf(norm2_sub * (float) sub_dim);
	if (unlikely(c_sub <= 1e-6f || c_sub >= 0.999999f))
		return false;

	hdr->half_norm2_x = 0.5f * norm2;
	hdr->inv_norm2_x = 1.0f / norm2;
	if (sq->filter_mode == HNSW_DF_MODE_RABITQ_SSD)
	{
		float		ratio = (float) padded / (float) sub_dim; /* 2.0 */

		eff_c2 = (c_sub * c_sub) / ratio;
		hdr->scale_x = (norm2_sub / raw_ip) * ratio;
		hdr->err_coef_x = norm2 * (1.0f - eff_c2) / (eff_c2 * (float) (sub_dim - 1));
	}
	else
	{
		eff_c2 = c_sub * c_sub;
		hdr->scale_x = norm2 / raw_ip;
		hdr->err_coef_x = norm2 * (1.0f - eff_c2) / (eff_c2 * (float) (sub_dim - 1));
	}
	return true;
}

HNSW_DIST_FILTER_TARGET_AVX2
static int
HnswRabitqEvalCandAvx2(HnswDistFilterQuery *sq, int32 slot_idx,
					   BlockNumber blkno, OffsetNumber offno,
					   float half_q_minus_max, HnswDistFilterStage1State *st)
{
	HnswDistFilterSlot *slot = HnswDistFilterGetSlot(sq, slot_idx);
	HnswDistFilterSlotHeader *hdr = &slot->hdr;
	uint64		s1;
	uint64		s2;
	uint64		blk_gen;
	uint64		cur_gen;
	uint32		bg_idx;
	pg_atomic_uint64 *bg_ptr;
	float		half_norm2_x;
	float		inv_norm2_x;
	float		scale_x;
	float		err_coef_x;
	int32		dot_1b;
	float		dot_est;

	(void) st;
	s1 = pg_atomic_read_u64(&hdr->seq);
	if (unlikely((s1 & 1ULL) != 0))
		return 0;
	pg_read_barrier();
	if (unlikely(hdr->dbOid != sq->dbOid || hdr->relNode != sq->relNode ||
				 hdr->blkno != blkno || hdr->offno != offno ||
				 hdr->dim != sq->dim))
		return 0;
	blk_gen = hdr->blk_gen;
	half_norm2_x = hdr->half_norm2_x;
	inv_norm2_x = hdr->inv_norm2_x;
	scale_x = hdr->scale_x;
	err_coef_x = hdr->err_coef_x;
	bg_idx = HnswDistFilterBlkGenIdx(sq->rel_hash, blkno);
	bg_ptr = &hnsw_dist_filter_blk_gen[bg_idx];
	__builtin_prefetch(bg_ptr, 0, 3);
	dot_1b = hnsw_dist_filter_cpu_vnni
		? HnswDistFilterDot1BitPlaneVnni(sq->q_i8, slot->payload, (int) sq->res_nchunks1)
		: HnswDistFilterDot1BitPlaneAvx2(sq->q_i8, slot->payload, (int) sq->res_nchunks1);
	pg_read_barrier();
	s2 = pg_atomic_read_u64(&hdr->seq);
	cur_gen = pg_atomic_read_u64(bg_ptr);
	if (unlikely(s1 != s2 || (cur_gen & UINT64CONST(0xFFFF)) != 0 || cur_gen != blk_gen))
		return 0;

	dot_est = sq->q_scale * (float) ((dot_1b << 1) - sq->C_q) * scale_x;
	return HnswDistFilterCheckBound(sq, half_norm2_x, inv_norm2_x, err_coef_x,
									dot_est, half_q_minus_max) ? 2 : 1;
}

/* --- ExRaBitQ 2-bit & 4-bit --- */

HNSW_DIST_FILTER_TARGET_AVX2
static void
HnswExRabitqPrepareQueryAvx2(HnswDistFilterQuery *sq, const float *q_src)
{
	int			dim = (int) sq->dim;
	int			nchunks = (dim + 127) >> 7;
	int			padded = nchunks << 7;
	int			res_bytes = (sq->filter_mode == HNSW_DF_MODE_EXRABITQ_4B)
		? (nchunks * 64)
		: (nchunks * 32);
	float		q_rot[HNSW_DIST_FILTER_MAX_DIM];
	uint8		slot_lines = (uint8) ((64 + res_bytes + 63) >> 6);

	HnswDistFilterRotateVecAvx2(dim, q_src, q_rot, nchunks);
	sq->nchunks = (uint16) nchunks;
	sq->nchunks1 = (uint16) ((nchunks + 1) >> 1);
	sq->sub_dim = (uint16) padded;
	sq->res_bytes = (uint16) res_bytes;
	HnswDistFilterSetSlotGeometry(sq, slot_lines);

	if (!HnswDistFilterQuantizeI8Avx2(q_rot, padded, padded,
									  sq->q_i8, &sq->q_scale, &sq->C_q))
		return;
	sq->active = true;
}

HNSW_DIST_FILTER_TARGET_AVX2
static bool
HnswExRabitqEncodeSlotAvx2(const HnswDistFilterQuery *sq, const float *x_src,
						   float norm2, HnswDistFilterSlot *slot, uint8 tier)
{
	int			nchunks = (int) sq->nchunks;
	int			padded = nchunks << 7;
	float		x_rot[HNSW_DIST_FILTER_MAX_DIM];
	float		sigma = sqrtf(norm2 / (float) padded);
	bool		is_4b = (sq->filter_mode == HNSW_DF_MODE_EXRABITQ_4B);
	float		inv_delta = is_4b ? (1.0f / (sigma * 0.30f)) : (1.0f / (sigma * 0.995f));
	float		half_shift = is_4b ? 8.0f : 2.0f;
	float		center = is_4b ? 7.5f : 1.5f;
	float		max_lvl = is_4b ? 15.0f : 3.0f;
	const __m256 vinvd = _mm256_set1_ps(inv_delta);
	const __m256 vshift = _mm256_set1_ps(half_shift);
	const __m256 vcenter = _mm256_set1_ps(center);
	const __m256 vzero = _mm256_setzero_ps();
	const __m256 vmax = _mm256_set1_ps(max_lvl);
	const __m256i mask_03 = _mm256_set1_epi8(0x03);
	const __m256i idx_perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
	__m256		vip = _mm256_setzero_ps();
	__m256		vn2 = _mm256_setzero_ps();
	float		tmpf[8];
	float		raw_ip = 0.0f;
	float		norm2_q = 0.0f;
	float		c;
	HnswDistFilterSlotHeader *hdr = &slot->hdr;
	uint8	   *hi_dst = slot->payload;
	uint8	   *lo_dst = is_4b ? (slot->payload + nchunks * 32) : slot->payload;

	(void) tier;
	HnswDistFilterRotateVecAvx2((int) sq->dim, x_src, x_rot, nchunks);

	for (int ch = 0; ch < nchunks; ch++)
	{
		const float *p = x_rot + (ch << 7);
		__m256i		u[4];

		for (int sub = 0; sub < 4; sub++)
		{
			const float *ps = p + (sub << 5);
			__m256		f0 = _mm256_min_ps(_mm256_max_ps(_mm256_floor_ps(_mm256_fmadd_ps(_mm256_loadu_ps(ps + 0), vinvd, vshift)), vzero), vmax);
			__m256		f1 = _mm256_min_ps(_mm256_max_ps(_mm256_floor_ps(_mm256_fmadd_ps(_mm256_loadu_ps(ps + 8), vinvd, vshift)), vzero), vmax);
			__m256		f2 = _mm256_min_ps(_mm256_max_ps(_mm256_floor_ps(_mm256_fmadd_ps(_mm256_loadu_ps(ps + 16), vinvd, vshift)), vzero), vmax);
			__m256		f3 = _mm256_min_ps(_mm256_max_ps(_mm256_floor_ps(_mm256_fmadd_ps(_mm256_loadu_ps(ps + 24), vinvd, vshift)), vzero), vmax);
			__m256		h0 = _mm256_sub_ps(f0, vcenter);
			__m256		h1 = _mm256_sub_ps(f1, vcenter);
			__m256		h2 = _mm256_sub_ps(f2, vcenter);
			__m256		h3 = _mm256_sub_ps(f3, vcenter);

			vip = _mm256_fmadd_ps(_mm256_loadu_ps(ps + 0), h0, vip);
			vip = _mm256_fmadd_ps(_mm256_loadu_ps(ps + 8), h1, vip);
			vip = _mm256_fmadd_ps(_mm256_loadu_ps(ps + 16), h2, vip);
			vip = _mm256_fmadd_ps(_mm256_loadu_ps(ps + 24), h3, vip);
			vn2 = _mm256_fmadd_ps(h0, h0, vn2);
			vn2 = _mm256_fmadd_ps(h1, h1, vn2);
			vn2 = _mm256_fmadd_ps(h2, h2, vn2);
			vn2 = _mm256_fmadd_ps(h3, h3, vn2);

			u[sub] = _mm256_permutevar8x32_epi32(
				_mm256_packus_epi16(
					_mm256_packs_epi32(_mm256_cvttps_epi32(f0), _mm256_cvttps_epi32(f1)),
					_mm256_packs_epi32(_mm256_cvttps_epi32(f2), _mm256_cvttps_epi32(f3))),
				idx_perm);
		}

		if (is_4b)
		{
			__m256i		hp = _mm256_or_si256(
				_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(u[0], 2), mask_03),
								_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(u[1], 2), mask_03), 2)),
				_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(u[2], 2), mask_03), 4),
								_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(u[3], 2), mask_03), 6)));

			_mm256_storeu_si256((__m256i *) (hi_dst + (ch << 5)), hp);
		}
		{
			__m256i		lp = _mm256_or_si256(
				_mm256_or_si256(_mm256_and_si256(u[0], mask_03),
								_mm256_slli_epi16(_mm256_and_si256(u[1], mask_03), 2)),
				_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(u[2], mask_03), 4),
								_mm256_slli_epi16(_mm256_and_si256(u[3], mask_03), 6)));

			_mm256_storeu_si256((__m256i *) (lo_dst + (ch << 5)), lp);
		}
	}

	_mm256_storeu_ps(tmpf, vip);
	for (int k = 0; k < 8; k++)
		raw_ip += tmpf[k];
	_mm256_storeu_ps(tmpf, vn2);
	for (int k = 0; k < 8; k++)
		norm2_q += tmpf[k];
	if (unlikely(raw_ip <= 1e-12f || norm2_q <= 1.0f))
		return false;

	c = raw_ip / sqrtf(norm2 * norm2_q);
	if (unlikely(c <= 1e-6f || c >= 0.999999f))
		return false;

	hdr->half_norm2_x = 0.5f * norm2;
	hdr->inv_norm2_x = 1.0f / norm2;
	hdr->scale_x = norm2 / raw_ip;
	hdr->err_coef_x = norm2 * (1.0f - c * c) / (c * c * (float) (padded - 1));
	return true;
}

HNSW_DIST_FILTER_TARGET_AVX2
static int
HnswExRabitqEvalCandAvx2(HnswDistFilterQuery *sq, int32 slot_idx,
						 BlockNumber blkno, OffsetNumber offno,
						 float half_q_minus_max, HnswDistFilterStage1State *st)
{
	HnswDistFilterSlot *slot = HnswDistFilterGetSlot(sq, slot_idx);
	HnswDistFilterSlotHeader *hdr = &slot->hdr;
	bool		is_4b = (sq->filter_mode == HNSW_DF_MODE_EXRABITQ_4B);
	uint64		s1;
	uint64		s2;
	uint64		blk_gen;
	uint64		cur_gen;
	uint32		bg_idx;
	pg_atomic_uint64 *bg_ptr;
	float		half_norm2_x;
	float		inv_norm2_x;
	float		scale_x;
	float		err_coef_x;
	int32		dot_q;
	float		dot_est;
	float		center = is_4b ? 7.5f : 1.5f;

	(void) st;
	s1 = pg_atomic_read_u64(&hdr->seq);
	if (unlikely((s1 & 1ULL) != 0))
		return 0;
	pg_read_barrier();
	if (unlikely(hdr->dbOid != sq->dbOid || hdr->relNode != sq->relNode ||
				 hdr->blkno != blkno || hdr->offno != offno ||
				 hdr->dim != sq->dim))
		return 0;
	blk_gen = hdr->blk_gen;
	half_norm2_x = hdr->half_norm2_x;
	inv_norm2_x = hdr->inv_norm2_x;
	scale_x = hdr->scale_x;
	err_coef_x = hdr->err_coef_x;
	bg_idx = HnswDistFilterBlkGenIdx(sq->rel_hash, blkno);
	bg_ptr = &hnsw_dist_filter_blk_gen[bg_idx];
	__builtin_prefetch(bg_ptr, 0, 3);

	if (is_4b)
	{
		int32		d_hi = hnsw_dist_filter_cpu_vnni
			? HnswDistFilterDot2BitPlaneVnni(sq->q_i8, slot->payload, (int) sq->nchunks)
			: HnswDistFilterDot2BitPlaneAvx2(sq->q_i8, slot->payload, (int) sq->nchunks);
		int32		d_lo = hnsw_dist_filter_cpu_vnni
			? HnswDistFilterDot2BitPlaneVnni(sq->q_i8, slot->payload + (int) sq->nchunks * 32, (int) sq->nchunks)
			: HnswDistFilterDot2BitPlaneAvx2(sq->q_i8, slot->payload + (int) sq->nchunks * 32, (int) sq->nchunks);

		dot_q = (d_hi << 2) + d_lo;
	}
	else
	{
		dot_q = hnsw_dist_filter_cpu_vnni
			? HnswDistFilterDot2BitPlaneVnni(sq->q_i8, slot->payload, (int) sq->nchunks)
			: HnswDistFilterDot2BitPlaneAvx2(sq->q_i8, slot->payload, (int) sq->nchunks);
	}

	pg_read_barrier();
	s2 = pg_atomic_read_u64(&hdr->seq);
	cur_gen = pg_atomic_read_u64(bg_ptr);
	if (unlikely(s1 != s2 || (cur_gen & UINT64CONST(0xFFFF)) != 0 || cur_gen != blk_gen))
		return 0;

	dot_est = sq->q_scale * ((float) dot_q - center * (float) sq->C_q) * scale_x;
	return HnswDistFilterCheckBound(sq, half_norm2_x, inv_norm2_x, err_coef_x,
									dot_est, half_q_minus_max) ? 2 : 1;
}

/* --- Robust Spectral-Split (r=32 int8 + 0.5b/1b residual + Vitter Reservoir + Energy/Mean Gates) --- */

static float hnsw_sp_Q[HNSW_SPECTRAL_RANK][HNSW_DIST_FILTER_MAX_DIM];
static float hnsw_sp_Y[HNSW_SPECTRAL_RANK][HNSW_DIST_FILTER_MAX_DIM];
static float hnsw_sp_mu[HNSW_DIST_FILTER_MAX_DIM];
static float hnsw_sp_row[HNSW_DIST_FILTER_MAX_DIM];

static Oid hnsw_sp_cache_db[HNSW_SPECTRAL_MAX_EPOCHS] = {0};
static RelFileNumber hnsw_sp_cache_rel[HNSW_SPECTRAL_MAX_EPOCHS] = {0};
static uint32 hnsw_sp_cache_epoch[HNSW_SPECTRAL_MAX_EPOCHS] = {0};
static float hnsw_sp_cache_mu[HNSW_SPECTRAL_MAX_EPOCHS][HNSW_DIST_FILTER_MAX_DIM];
static float hnsw_sp_cache_Ur[HNSW_SPECTRAL_MAX_EPOCHS][HNSW_SPECTRAL_RANK][HNSW_DIST_FILTER_MAX_DIM];

HNSW_DIST_FILTER_TARGET_AVX2
static inline float
HnswSpectralDotF32Avx2(const float *a, const float *b, int dim)
{
	__m256		acc = _mm256_setzero_ps();
	float		tmpf[8];
	float		s = 0.0f;
	int			i;

	for (i = 0; i + 8 <= dim; i += 8)
		acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
	_mm256_storeu_ps(tmpf, acc);
	for (int k = 0; k < 8; k++)
		s += tmpf[k];
	for (; i < dim; i++)
		s += a[i] * b[i];
	return s;
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline void
HnswSpectralAxpyF32Avx2(float *y, float alpha, const float *x, int dim)
{
	__m256		va = _mm256_set1_ps(alpha);
	int			i;

	for (i = 0; i + 8 <= dim; i += 8)
	{
		__m256		vy = _mm256_loadu_ps(y + i);

		vy = _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), vy);
		_mm256_storeu_ps(y + i, vy);
	}
	for (; i < dim; i++)
		y[i] += alpha * x[i];
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline void
HnswSpectralCvtFp16ToF32Avx2(const uint16 *src, float *dst, int dim)
{
	int			i;

	for (i = 0; i + 8 <= dim; i += 8)
	{
		__m256		v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (src + i)));

		_mm256_storeu_ps(dst + i, v);
	}
	for (; i < dim; i++)
		dst[i] = HalfToFloat4((half) src[i]);
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline void
HnswSpectralCvtF32ToFp16Avx2(const float *src, uint16 *dst, int dim)
{
	int			i;

	for (i = 0; i + 8 <= dim; i += 8)
	{
		__m128i		h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);

		_mm_storeu_si128((__m128i *) (dst + i), h);
	}
	for (; i < dim; i++)
		dst[i] = (uint16) Float4ToHalf(src[i]);
}

HNSW_DIST_FILTER_TARGET_AVX2
static void
HnswSpectralMgsOrthonormalizeAvx2(float basis[HNSW_SPECTRAL_RANK][HNSW_DIST_FILTER_MAX_DIM],
								  int r, int dim)
{
	for (int k = 0; k < r; k++)
	{
		float		norm2;
		float		inv;

		for (int prev = 0; prev < k; prev++)
		{
			float		proj = HnswSpectralDotF32Avx2(basis[k], basis[prev], dim);

			HnswSpectralAxpyF32Avx2(basis[k], -proj, basis[prev], dim);
		}
		norm2 = HnswSpectralDotF32Avx2(basis[k], basis[k], dim);
		if (norm2 <= 1e-20f)
		{
			uint64		s = hnsw_dist_filter_mix64((uint64) k * 0x9e3779b97f4a7c15ULL + 17ULL);

			for (int j = 0; j < dim; j++)
			{
				s = hnsw_dist_filter_mix64(s + (uint64) j);
				basis[k][j] = (s & 1ULL) ? 1.0f : -1.0f;
			}
			for (int prev = 0; prev < k; prev++)
			{
				float		proj = HnswSpectralDotF32Avx2(basis[k], basis[prev], dim);

				HnswSpectralAxpyF32Avx2(basis[k], -proj, basis[prev], dim);
			}
			norm2 = HnswSpectralDotF32Avx2(basis[k], basis[k], dim);
		}
		inv = 1.0f / sqrtf(norm2 + 1e-20f);
		for (int j = 0; j < dim; j++)
			basis[k][j] *= inv;
	}
}

static HnswSpectralRelState *
HnswSpectralGetRelState(Oid dbOid, RelFileNumber relNode, uint16 dim, bool create)
{
	HnswSpectralRelState *empty = NULL;
	uint64		min_seen = UINT64_MAX;
	HnswSpectralRelState *lru = NULL;

	if (hnsw_spectral_rels == NULL)
		return NULL;

	for (int i = 0; i < HNSW_SPECTRAL_MAX_RELS; i++)
	{
		HnswSpectralRelState *r = &hnsw_spectral_rels[i];

		if (r->dbOid == dbOid && r->relNode == relNode && r->dim == dim)
			return r;
		if (r->dbOid == InvalidOid && empty == NULL)
			empty = r;
		else
		{
			uint64		sc = pg_atomic_read_u64(&r->seen_count);

			if (sc < min_seen)
			{
				min_seen = sc;
				lru = r;
			}
		}
	}

	if (!create)
		return NULL;

	{
		HnswSpectralRelState *target = (empty != NULL) ? empty : lru;
		uint32		expected = 0;

		if (target == NULL)
			return NULL;
		if (!pg_atomic_compare_exchange_u32(&target->lock, &expected, 1))
			return NULL;

		if (!(target->dbOid == dbOid && target->relNode == relNode && target->dim == dim))
		{
			target->dbOid = dbOid;
			target->relNode = relNode;
			target->dim = dim;
			pg_atomic_write_u64(&target->seen_count, 0);
			target->curr_epoch = 0;
			target->res_count = 0;
			target->last_recompute_seen = 0;
			target->rng_state = (uint32) (dbOid ^ relNode ^ 0x9e3779b9U);
			target->active_epoch_idx = 0;
			for (int e = 0; e < HNSW_SPECTRAL_MAX_EPOCHS; e++)
				target->epochs[e].valid = false;
		}
		pg_write_barrier();
		pg_atomic_write_u32(&target->lock, 0);
		return target;
	}
}

HNSW_DIST_FILTER_TARGET_AVX2
static float
HnswSpectralEvalEnergyAvx2(HnswSpectralRelState *rel, int ns, int dim,
						   const float basis[HNSW_SPECTRAL_RANK][HNSW_DIST_FILTER_MAX_DIM],
						   const float *mu, float *e_tot_out)
{
	float		e_tot = 0.0f;
	float		e_top = 0.0f;

	for (int i = 0; i < ns; i++)
	{
		HnswSpectralCvtFp16ToF32Avx2(rel->reservoir_fp16[i], hnsw_sp_row, dim);
		for (int j = 0; j < dim; j++)
			hnsw_sp_row[j] -= mu[j];
		e_tot += HnswSpectralDotF32Avx2(hnsw_sp_row, hnsw_sp_row, dim);
		for (int k = 0; k < HNSW_SPECTRAL_RANK; k++)
		{
			float		p = HnswSpectralDotF32Avx2(hnsw_sp_row, basis[k], dim);

			e_top += p * p;
		}
	}
	*e_tot_out = e_tot;
	return (e_tot > 1e-12f) ? (e_top / e_tot) : 0.0f;
}

HNSW_DIST_FILTER_TARGET_AVX2
static void
HnswSpectralRecomputeBasisAvx2(HnswSpectralRelState *rel)
{
	int			ns = (int) rel->res_count;
	int			dim = (int) rel->dim;
	float		inv_ns;
	float		norm2_mu;
	float		e_tot = 0.0f;
	float		eta;
	float		tau = (dim <= 384) ? 0.45f : 0.22f;
	uint32		next_idx;
	HnswSpectralEpochData *ep;

	if (ns < 64)
		return;
	inv_ns = 1.0f / (float) ns;

	memset(hnsw_sp_mu, 0, (Size) dim * sizeof(float));
	for (int i = 0; i < ns; i++)
	{
		HnswSpectralCvtFp16ToF32Avx2(rel->reservoir_fp16[i], hnsw_sp_row, dim);
		HnswSpectralAxpyF32Avx2(hnsw_sp_mu, inv_ns, hnsw_sp_row, dim);
	}
	norm2_mu = HnswSpectralDotF32Avx2(hnsw_sp_mu, hnsw_sp_mu, dim);

	/* Deterministic Rademacher initialization for subspace iteration */
	for (int k = 0; k < HNSW_SPECTRAL_RANK; k++)
	{
		uint64		s = hnsw_dist_filter_mix64((uint64) (k + 1) * 0xbf58476d1ce4e5b9ULL);

		for (int j = 0; j < dim; j++)
		{
			s = hnsw_dist_filter_mix64(s + (uint64) j);
			hnsw_sp_Q[k][j] = (s & 1ULL) ? 1.0f : -1.0f;
		}
	}
	HnswSpectralMgsOrthonormalizeAvx2(hnsw_sp_Q, HNSW_SPECTRAL_RANK, dim);

	/* 4 iterations of Block Power Iteration: Y = X_c^T (X_c Q) */
	for (int iter = 0; iter < 4; iter++)
	{
		for (int k = 0; k < HNSW_SPECTRAL_RANK; k++)
			memset(hnsw_sp_Y[k], 0, (Size) dim * sizeof(float));

		for (int i = 0; i < ns; i++)
		{
			HnswSpectralCvtFp16ToF32Avx2(rel->reservoir_fp16[i], hnsw_sp_row, dim);
			for (int j = 0; j < dim; j++)
				hnsw_sp_row[j] -= hnsw_sp_mu[j];

			for (int k = 0; k < HNSW_SPECTRAL_RANK; k++)
			{
				float		proj = HnswSpectralDotF32Avx2(hnsw_sp_row, hnsw_sp_Q[k], dim);

				HnswSpectralAxpyF32Avx2(hnsw_sp_Y[k], proj, hnsw_sp_row, dim);
			}
		}
		for (int k = 0; k < HNSW_SPECTRAL_RANK; k++)
			memcpy(hnsw_sp_Q[k], hnsw_sp_Y[k], (Size) dim * sizeof(float));
		HnswSpectralMgsOrthonormalizeAvx2(hnsw_sp_Q, HNSW_SPECTRAL_RANK, dim);
	}

	eta = HnswSpectralEvalEnergyAvx2(rel, ns, dim, hnsw_sp_Q, hnsw_sp_mu, &e_tot);
	next_idx = rel->curr_epoch % HNSW_SPECTRAL_MAX_EPOCHS;
	ep = &rel->epochs[next_idx];
	ep->valid = false;
	pg_write_barrier();

	ep->epoch_id = rel->curr_epoch + 1U;
	ep->r_active = (eta >= tau);
	ep->use_mu = (norm2_mu > 1e-12f);
	ep->norm2_mu = norm2_mu;
	ep->eta_captured = eta;
	HnswSpectralCvtF32ToFp16Avx2(hnsw_sp_mu, ep->mu_fp16, dim);
	if (ep->r_active)
	{
		for (int k = 0; k < HNSW_SPECTRAL_RANK; k++)
			HnswSpectralCvtF32ToFp16Avx2(hnsw_sp_Q[k], ep->U_r_fp16[k], dim);
	}
	pg_write_barrier();
	ep->valid = true;
	pg_write_barrier();
	rel->active_epoch_idx = next_idx;
	rel->curr_epoch = ep->epoch_id;
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline void
HnswSpectralSubVecAvx2(const float *a, const float *b, float *out, int dim)
{
	int			i;

	for (i = 0; i + 8 <= dim; i += 8)
		_mm256_storeu_ps(out + i, _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
	for (; i < dim; i++)
		out[i] = a[i] - b[i];
}

HNSW_DIST_FILTER_TARGET_AVX2
static void
HnswSpectralProjectAndSubtractAvx2(const float *x_in,
								   const float basis[HNSW_SPECTRAL_RANK][HNSW_DIST_FILTER_MAX_DIM],
								   int dim, float *top_out, float *res_out,
								   float scale_deq, const int8 *top_i8)
{
	/* Compute top_out[0..31] 8 rows at a time to halve x_in memory passes */
	for (int k = 0; k < HNSW_SPECTRAL_RANK; k += 8)
	{
		const float *u0 = basis[k + 0];
		const float *u1 = basis[k + 1];
		const float *u2 = basis[k + 2];
		const float *u3 = basis[k + 3];
		const float *u4 = basis[k + 4];
		const float *u5 = basis[k + 5];
		const float *u6 = basis[k + 6];
		const float *u7 = basis[k + 7];
		__m256		a0 = _mm256_setzero_ps();
		__m256		a1 = _mm256_setzero_ps();
		__m256		a2 = _mm256_setzero_ps();
		__m256		a3 = _mm256_setzero_ps();
		__m256		a4 = _mm256_setzero_ps();
		__m256		a5 = _mm256_setzero_ps();
		__m256		a6 = _mm256_setzero_ps();
		__m256		a7 = _mm256_setzero_ps();
		float		t[8][8];
		float		s[8] = {0};
		int			i;

		for (i = 0; i + 8 <= dim; i += 8)
		{
			__m256		vx = _mm256_loadu_ps(x_in + i);

			a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(u0 + i), a0);
			a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(u1 + i), a1);
			a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(u2 + i), a2);
			a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(u3 + i), a3);
			a4 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(u4 + i), a4);
			a5 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(u5 + i), a5);
			a6 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(u6 + i), a6);
			a7 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(u7 + i), a7);
		}
		_mm256_storeu_ps(t[0], a0);
		_mm256_storeu_ps(t[1], a1);
		_mm256_storeu_ps(t[2], a2);
		_mm256_storeu_ps(t[3], a3);
		_mm256_storeu_ps(t[4], a4);
		_mm256_storeu_ps(t[5], a5);
		_mm256_storeu_ps(t[6], a6);
		_mm256_storeu_ps(t[7], a7);
		for (int r = 0; r < 8; r++)
			for (int j = 0; j < 8; j++)
				s[r] += t[r][j];
		for (; i < dim; i++)
		{
			float		vx = x_in[i];

			s[0] += vx * u0[i];
			s[1] += vx * u1[i];
			s[2] += vx * u2[i];
			s[3] += vx * u3[i];
			s[4] += vx * u4[i];
			s[5] += vx * u5[i];
			s[6] += vx * u6[i];
			s[7] += vx * u7[i];
		}
		for (int r = 0; r < 8; r++)
			top_out[k + r] = s[r];
	}

	if (res_out != NULL && top_i8 == NULL)
	{
		memcpy(res_out, x_in, (Size) dim * sizeof(float));
		for (int k = 0; k < HNSW_SPECTRAL_RANK; k += 8)
		{
			__m256		v0 = _mm256_set1_ps(top_out[k + 0]);
			__m256		v1 = _mm256_set1_ps(top_out[k + 1]);
			__m256		v2 = _mm256_set1_ps(top_out[k + 2]);
			__m256		v3 = _mm256_set1_ps(top_out[k + 3]);
			__m256		v4 = _mm256_set1_ps(top_out[k + 4]);
			__m256		v5 = _mm256_set1_ps(top_out[k + 5]);
			__m256		v6 = _mm256_set1_ps(top_out[k + 6]);
			__m256		v7 = _mm256_set1_ps(top_out[k + 7]);
			const float *u0 = basis[k + 0];
			const float *u1 = basis[k + 1];
			const float *u2 = basis[k + 2];
			const float *u3 = basis[k + 3];
			const float *u4 = basis[k + 4];
			const float *u5 = basis[k + 5];
			const float *u6 = basis[k + 6];
			const float *u7 = basis[k + 7];
			int			i;

			for (i = 0; i + 8 <= dim; i += 8)
			{
				__m256		vr = _mm256_loadu_ps(res_out + i);

				vr = _mm256_fnmadd_ps(v0, _mm256_loadu_ps(u0 + i), vr);
				vr = _mm256_fnmadd_ps(v1, _mm256_loadu_ps(u1 + i), vr);
				vr = _mm256_fnmadd_ps(v2, _mm256_loadu_ps(u2 + i), vr);
				vr = _mm256_fnmadd_ps(v3, _mm256_loadu_ps(u3 + i), vr);
				vr = _mm256_fnmadd_ps(v4, _mm256_loadu_ps(u4 + i), vr);
				vr = _mm256_fnmadd_ps(v5, _mm256_loadu_ps(u5 + i), vr);
				vr = _mm256_fnmadd_ps(v6, _mm256_loadu_ps(u6 + i), vr);
				vr = _mm256_fnmadd_ps(v7, _mm256_loadu_ps(u7 + i), vr);
				_mm256_storeu_ps(res_out + i, vr);
			}
			for (; i < dim; i++)
				res_out[i] -= top_out[k + 0] * u0[i] + top_out[k + 1] * u1[i] +
					top_out[k + 2] * u2[i] + top_out[k + 3] * u3[i] +
					top_out[k + 4] * u4[i] + top_out[k + 5] * u5[i] +
					top_out[k + 6] * u6[i] + top_out[k + 7] * u7[i];
		}
	}
	(void) scale_deq;
}

HNSW_DIST_FILTER_TARGET_AVX2
static void
HnswSpectralSubtractI8Avx2(const float *x_in,
						   const float basis[HNSW_SPECTRAL_RANK][HNSW_DIST_FILTER_MAX_DIM],
						   int dim, float scale_top, const int8 *top_i8, float *res_out)
{
	memcpy(res_out, x_in, (Size) dim * sizeof(float));
	for (int k = 0; k < HNSW_SPECTRAL_RANK; k += 8)
	{
		__m256		v0 = _mm256_set1_ps((float) top_i8[k + 0] * scale_top);
		__m256		v1 = _mm256_set1_ps((float) top_i8[k + 1] * scale_top);
		__m256		v2 = _mm256_set1_ps((float) top_i8[k + 2] * scale_top);
		__m256		v3 = _mm256_set1_ps((float) top_i8[k + 3] * scale_top);
		__m256		v4 = _mm256_set1_ps((float) top_i8[k + 4] * scale_top);
		__m256		v5 = _mm256_set1_ps((float) top_i8[k + 5] * scale_top);
		__m256		v6 = _mm256_set1_ps((float) top_i8[k + 6] * scale_top);
		__m256		v7 = _mm256_set1_ps((float) top_i8[k + 7] * scale_top);
		const float *u0 = basis[k + 0];
		const float *u1 = basis[k + 1];
		const float *u2 = basis[k + 2];
		const float *u3 = basis[k + 3];
		const float *u4 = basis[k + 4];
		const float *u5 = basis[k + 5];
		const float *u6 = basis[k + 6];
		const float *u7 = basis[k + 7];
		int			i;

		for (i = 0; i + 8 <= dim; i += 8)
		{
			__m256		vr = _mm256_loadu_ps(res_out + i);

			vr = _mm256_fnmadd_ps(v0, _mm256_loadu_ps(u0 + i), vr);
			vr = _mm256_fnmadd_ps(v1, _mm256_loadu_ps(u1 + i), vr);
			vr = _mm256_fnmadd_ps(v2, _mm256_loadu_ps(u2 + i), vr);
			vr = _mm256_fnmadd_ps(v3, _mm256_loadu_ps(u3 + i), vr);
			vr = _mm256_fnmadd_ps(v4, _mm256_loadu_ps(u4 + i), vr);
			vr = _mm256_fnmadd_ps(v5, _mm256_loadu_ps(u5 + i), vr);
			vr = _mm256_fnmadd_ps(v6, _mm256_loadu_ps(u6 + i), vr);
			vr = _mm256_fnmadd_ps(v7, _mm256_loadu_ps(u7 + i), vr);
			_mm256_storeu_ps(res_out + i, vr);
		}
		for (; i < dim; i++)
			res_out[i] -= ((float) top_i8[k + 0] * u0[i] + (float) top_i8[k + 1] * u1[i] +
						   (float) top_i8[k + 2] * u2[i] + (float) top_i8[k + 3] * u3[i] +
						   (float) top_i8[k + 4] * u4[i] + (float) top_i8[k + 5] * u5[i] +
						   (float) top_i8[k + 6] * u6[i] + (float) top_i8[k + 7] * u7[i]) * scale_top;
	}
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline uint32
HnswSpectralEnsureLocalCacheAvx2(Oid dbOid, RelFileNumber relNode, int dim,
								 const HnswSpectralEpochData *ep)
{
	uint32		slot = ep->epoch_id % HNSW_SPECTRAL_MAX_EPOCHS;

	if (likely(hnsw_sp_cache_db[slot] == dbOid && hnsw_sp_cache_rel[slot] == relNode &&
			   hnsw_sp_cache_epoch[slot] == ep->epoch_id))
		return slot;
	if (ep->use_mu)
		HnswSpectralCvtFp16ToF32Avx2(ep->mu_fp16, hnsw_sp_cache_mu[slot], dim);
	if (ep->r_active)
	{
		for (int k = 0; k < HNSW_SPECTRAL_RANK; k++)
			HnswSpectralCvtFp16ToF32Avx2(ep->U_r_fp16[k], hnsw_sp_cache_Ur[slot][k], dim);
	}
	hnsw_sp_cache_db[slot] = dbOid;
	hnsw_sp_cache_rel[slot] = relNode;
	hnsw_sp_cache_epoch[slot] = ep->epoch_id;
	return slot;
}

HNSW_DIST_FILTER_TARGET_AVX2
static void
HnswSpectralObserveVectorAvx2(Oid dbOid, RelFileNumber relNode, uint16 dim, const float *x_vec)
{
	HnswSpectralRelState *rel = HnswSpectralGetRelState(dbOid, relNode, dim, true);
	uint64		seen;
	uint32		expected = 0;
	bool		should_insert = false;
	uint32		slot_idx = 0;

	static uint32 local_seen_batch = 0;

	if (rel == NULL)
		return;

	if (pg_atomic_read_u64(&rel->seen_count) >= 4096ULL)
	{
		if ((++local_seen_batch & 31U) != 0)
			return;
		seen = pg_atomic_fetch_add_u64(&rel->seen_count, 32ULL) + 32ULL;
		{
			uint32		r = (uint32) hnsw_dist_filter_mix64(seen ^ (uint64) rel->rng_state);

			if ((uint64) (r % (uint32) seen) < (uint64) HNSW_SPECTRAL_RESERVOIR_CAP * 32ULL)
			{
				should_insert = true;
				slot_idx = r % HNSW_SPECTRAL_RESERVOIR_CAP;
			}
		}
	}
	else
	{
		seen = pg_atomic_fetch_add_u64(&rel->seen_count, 1ULL) + 1ULL;
		if (seen <= HNSW_SPECTRAL_RESERVOIR_CAP)
		{
			should_insert = true;
		}
		else
		{
			/* Vitter Reservoir sampling: keep with prob 512 / seen */
			uint32		r = (uint32) hnsw_dist_filter_mix64(seen ^ (uint64) rel->rng_state);

			if ((uint64) (r % (uint32) seen) < HNSW_SPECTRAL_RESERVOIR_CAP)
			{
				should_insert = true;
				slot_idx = r % HNSW_SPECTRAL_RESERVOIR_CAP;
			}
		}
	}

	if (!should_insert)
		return;

	if (!pg_atomic_compare_exchange_u32(&rel->lock, &expected, 1))
		return;

	if (rel->res_count < HNSW_SPECTRAL_RESERVOIR_CAP)
	{
		slot_idx = rel->res_count;
		rel->res_count++;
	}
	HnswSpectralCvtF32ToFp16Avx2(x_vec, rel->reservoir_fp16[slot_idx], (int) dim);

	/* Clean 2-stage warmup at 256 and 512, then rare drift-check every 32768 inserts */
	if ((rel->curr_epoch == 0 && rel->res_count >= 256) ||
		(rel->curr_epoch == 1 && rel->res_count >= 512) ||
		(seen - (uint64) rel->last_recompute_seen >= 32768ULL))
	{
		bool		need_recompute = (rel->curr_epoch < 2);

		if (!need_recompute && rel->epochs[rel->active_epoch_idx].valid)
		{
			const HnswSpectralEpochData *cur = &rel->epochs[rel->active_epoch_idx];
			float		e_tot = 0.0f;
			float		tau = ((int) dim <= 384) ? 0.45f : 0.22f;

			if (cur->r_active)
			{
				float		eta_now;

				HnswSpectralCvtFp16ToF32Avx2(cur->mu_fp16, hnsw_sp_mu, (int) dim);
				for (int k = 0; k < HNSW_SPECTRAL_RANK; k++)
					HnswSpectralCvtFp16ToF32Avx2(cur->U_r_fp16[k], hnsw_sp_Q[k], (int) dim);
				eta_now = HnswSpectralEvalEnergyAvx2(rel, (int) rel->res_count, (int) dim,
													 hnsw_sp_Q, hnsw_sp_mu, &e_tot);
				if (eta_now < tau * 0.70f || eta_now < cur->eta_captured * 0.65f)
					need_recompute = true;
			}
		}

		rel->last_recompute_seen = (uint32) seen;
		if (need_recompute)
			HnswSpectralRecomputeBasisAvx2(rel);
	}

	pg_write_barrier();
	pg_atomic_write_u32(&rel->lock, 0);
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline __m256i
HnswSpectralPackSliceBits32Avx2(__m256i m0, __m256i m1, __m256i m2, __m256i m3)
{
	const __m256i idx_perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
	__m256i		p16_lo = _mm256_packs_epi32(m0, m1);
	__m256i		p16_hi = _mm256_packs_epi32(m2, m3);
	__m256i		p8 = _mm256_packus_epi16(p16_lo, p16_hi);

	return _mm256_permutevar8x32_epi32(p8, idx_perm);
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline void
HnswSpectralPack1BitSplitAvx2(const float *x_rot, int padded, int plane_bytes,
							  int half_chunks1, uint8 *out_bits,
							  float *raw_ip05_out, float *norm2_05_out,
							  float *raw_ip1_out, float *norm2_1_out)
{
	const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
	const __m256 vzero = _mm256_setzero_ps();
	__m256		vip = _mm256_setzero_ps();
	__m256		vn2 = _mm256_setzero_ps();
	float		tmpf[8];
	float		raw_ip05 = 0.0f;
	float		norm2_05 = 0.0f;
	float		raw_ip1 = 0.0f;
	float		norm2_1 = 0.0f;
	int			nchunks_sub = (padded + 255) >> 8;

	if ((nchunks_sub << 5) < plane_bytes)
		memset(out_bits, 0, (Size) plane_bytes);

	for (int c = 0; c < nchunks_sub; c++)
	{
		int			base = c << 8;
		int			rem = padded - base;
		uint8	   *dst = out_bits + (c << 5);

		if (half_chunks1 > 0 && c == half_chunks1)
		{
			_mm256_storeu_ps(tmpf, vip);
			for (int k = 0; k < 8; k++)
				raw_ip05 += tmpf[k];
			_mm256_storeu_ps(tmpf, vn2);
			for (int k = 0; k < 8; k++)
				norm2_05 += tmpf[k];
		}

		if (rem >= 256)
		{
			__m256i		u[8];
			__m256i		packed;

			for (int sl = 0; sl < 8; sl++)
			{
				const float *p = x_rot + base + (sl << 5);
				__m256		v0 = _mm256_loadu_ps(p + 0);
				__m256		v1 = _mm256_loadu_ps(p + 8);
				__m256		v2 = _mm256_loadu_ps(p + 16);
				__m256		v3 = _mm256_loadu_ps(p + 24);
				__m256i		m0 = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cmp_ps(v0, vzero, _CMP_GE_OQ)), 31);
				__m256i		m1 = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cmp_ps(v1, vzero, _CMP_GE_OQ)), 31);
				__m256i		m2 = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cmp_ps(v2, vzero, _CMP_GE_OQ)), 31);
				__m256i		m3 = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cmp_ps(v3, vzero, _CMP_GE_OQ)), 31);

				vip = _mm256_add_ps(vip, _mm256_and_ps(v0, abs_mask));
				vip = _mm256_add_ps(vip, _mm256_and_ps(v1, abs_mask));
				vip = _mm256_add_ps(vip, _mm256_and_ps(v2, abs_mask));
				vip = _mm256_add_ps(vip, _mm256_and_ps(v3, abs_mask));
				vn2 = _mm256_fmadd_ps(v0, v0, vn2);
				vn2 = _mm256_fmadd_ps(v1, v1, vn2);
				vn2 = _mm256_fmadd_ps(v2, v2, vn2);
				vn2 = _mm256_fmadd_ps(v3, v3, vn2);
				u[sl] = HnswSpectralPackSliceBits32Avx2(m0, m1, m2, m3);
			}

			packed = _mm256_or_si256(
				_mm256_or_si256(
					_mm256_or_si256(u[0], _mm256_slli_epi16(u[1], 1)),
					_mm256_or_si256(_mm256_slli_epi16(u[2], 2), _mm256_slli_epi16(u[3], 3))),
				_mm256_or_si256(
					_mm256_or_si256(_mm256_slli_epi16(u[4], 4), _mm256_slli_epi16(u[5], 5)),
					_mm256_or_si256(_mm256_slli_epi16(u[6], 6), _mm256_slli_epi16(u[7], 7))));
			_mm256_storeu_si256((__m256i *) dst, packed);
		}
		else
		{
			memset(dst, 0, 32);
			for (int k = 0; k < rem; k++)
			{
				float		v = x_rot[base + k];
				int			sl = k >> 5;
				int			byte_i = k & 31;

				raw_ip1 += fabsf(v);
				norm2_1 += v * v;
				if (v >= 0.0f)
					dst[byte_i] |= (uint8) (1U << sl);
			}
		}
	}

	_mm256_storeu_ps(tmpf, vip);
	for (int k = 0; k < 8; k++)
		raw_ip1 += tmpf[k];
	_mm256_storeu_ps(tmpf, vn2);
	for (int k = 0; k < 8; k++)
		norm2_1 += tmpf[k];

	*raw_ip05_out = raw_ip05;
	*norm2_05_out = norm2_05;
	*raw_ip1_out = raw_ip1;
	*norm2_1_out = norm2_1;
}

/*
 * Pack a secondary spectral bit-plane (tier_idx = 1 -> b2, 2 -> b1, 3 -> b0)
 * on the nested 4-bit symmetric grid u in {0..15} with step delta = 0.30*sigma:
 *   u = (v >= 0) ? (8 + min(7, floor(v / delta)))
 *                : (7 - min(7, floor(-v / delta)))
 * Bit (3 - tier_idx) of u is emitted into the 1-bit packed plane, and the
 * (tier_idx + 1)-bit prefix reconstruction qh = (u >> (3 - tier_idx)) - center
 * is accumulated for RaBitQ scale and error bound calibration.
 */
HNSW_DIST_FILTER_TARGET_AVX2
static inline void
HnswSpectralPackTierPlaneAvx2(const float *x_rot, int padded, int plane_bytes,
							  float delta, int tier_idx, uint8 *out_bits,
							  float *raw_ip_out, float *norm2_out)
{
	static const float centers[4] = {0.5f, 1.5f, 3.5f, 7.5f};
	const int	bit_shift = 3 - tier_idx;
	const float center = centers[tier_idx & 3];
	const float inv_delta = (delta > 1e-20f) ? (1.0f / delta) : 0.0f;
	const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
	const __m256 vzero = _mm256_setzero_ps();
	const __m256 vinv_d = _mm256_set1_ps(inv_delta);
	const __m256 vf7 = _mm256_set1_ps(7.0f);
	const __m256 vcenter = _mm256_set1_ps(center);
	const __m256i v1 = _mm256_set1_epi32(1);
	const __m256i v7 = _mm256_set1_epi32(7);
	const __m256i v8 = _mm256_set1_epi32(8);
	__m256		vip = _mm256_setzero_ps();
	__m256		vn2 = _mm256_setzero_ps();
	float		tmpf[8];
	float		raw_ip = 0.0f;
	float		norm2 = 0.0f;
	int			nchunks_sub = (padded + 255) >> 8;

	if ((nchunks_sub << 5) < plane_bytes)
		memset(out_bits, 0, (Size) plane_bytes);

	for (int c = 0; c < nchunks_sub; c++)
	{
		int			base = c << 8;
		int			rem = padded - base;
		uint8	   *dst = out_bits + (c << 5);

		if (rem >= 256)
		{
			__m256i		u_plane[8];
			__m256i		packed;

			for (int sl = 0; sl < 8; sl++)
			{
				const float *p = x_rot + base + (sl << 5);
				__m256i		m[4];

				for (int q = 0; q < 4; q++)
				{
					__m256		v = _mm256_loadu_ps(p + (q << 3));
					__m256		va = _mm256_and_ps(v, abs_mask);
					__m256		scaled = _mm256_min_ps(_mm256_mul_ps(va, vinv_d), vf7);
					__m256i		bin_pos = _mm256_cvttps_epi32(scaled);
					__m256i		cmp_pos = _mm256_castps_si256(_mm256_cmp_ps(v, vzero, _CMP_GE_OQ));
					__m256i		u_pos = _mm256_add_epi32(v8, bin_pos);
					__m256i		u_neg = _mm256_sub_epi32(v7, bin_pos);
					__m256i		u4 = _mm256_blendv_epi8(u_neg, u_pos, cmp_pos);
					__m256i		prefix = _mm256_srli_epi32(u4, bit_shift);
					__m256		qh = _mm256_sub_ps(_mm256_cvtepi32_ps(prefix), vcenter);

					vip = _mm256_fmadd_ps(v, qh, vip);
					vn2 = _mm256_fmadd_ps(qh, qh, vn2);
					m[q] = _mm256_and_si256(prefix, v1);
				}

				u_plane[sl] = HnswSpectralPackSliceBits32Avx2(m[0], m[1], m[2], m[3]);
			}

			packed = _mm256_or_si256(
				_mm256_or_si256(
					_mm256_or_si256(u_plane[0], _mm256_slli_epi16(u_plane[1], 1)),
					_mm256_or_si256(_mm256_slli_epi16(u_plane[2], 2), _mm256_slli_epi16(u_plane[3], 3))),
				_mm256_or_si256(
					_mm256_or_si256(_mm256_slli_epi16(u_plane[4], 4), _mm256_slli_epi16(u_plane[5], 5)),
					_mm256_or_si256(_mm256_slli_epi16(u_plane[6], 6), _mm256_slli_epi16(u_plane[7], 7))));
			_mm256_storeu_si256((__m256i *) dst, packed);
		}
		else
		{
			memset(dst, 0, 32);
			for (int k = 0; k < rem; k++)
			{
				float		v = x_rot[base + k];
				float		sc = fabsf(v) * inv_delta;
				int			bin_pos = (sc >= 7.0f) ? 7 : (int) sc;
				int			u4 = (v >= 0.0f) ? (8 + bin_pos) : (7 - bin_pos);
				int			prefix = u4 >> bit_shift;
				float		qh = (float) prefix - center;
				int			sl = k >> 5;
				int			byte_i = k & 31;

				raw_ip += v * qh;
				norm2 += qh * qh;
				if (prefix & 1)
					dst[byte_i] |= (uint8) (1U << sl);
			}
		}
	}

	_mm256_storeu_ps(tmpf, vip);
	for (int k = 0; k < 8; k++)
		raw_ip += tmpf[k];
	_mm256_storeu_ps(tmpf, vn2);
	for (int k = 0; k < 8; k++)
		norm2 += tmpf[k];

	*raw_ip_out = raw_ip;
	*norm2_out = norm2;
}

HNSW_DIST_FILTER_TARGET_AVX2
static bool
HnswSpectralPrepareEpochAvx2(const HnswDistFilterQuery *sq,
							 const HnswSpectralEpochData *ep,
							 HnswSpectralQueryEpoch *qp)
{
	int			dim = (int) sq->dim;
	int			nchunks = (int) sq->nchunks;
	int			padded = nchunks << 7;
	int			nchunks1 = (nchunks + 1) >> 1;
	int			half_chunks1 = (nchunks1 >= 4) ? (nchunks1 >> 1) : 0;
	int			sub05_dim = (half_chunks1 << 8 < padded) ? (half_chunks1 << 8) : padded;
	float		q_work[HNSW_DIST_FILTER_MAX_DIM];
	float		q_res[HNSW_DIST_FILTER_MAX_DIM];
	float		q_rot[HNSW_DIST_FILTER_MAX_DIM];
	float		q_top[HNSW_SPECTRAL_RANK];
	float		q_res_norm2;

	qp->valid = false;
	qp->res_1b = true;
	qp->res_nchunks1 = (uint16) nchunks1;
	qp->half_chunks1 = (uint16) half_chunks1;

	if (ep == NULL || !ep->valid)
	{
		/* Epoch 0 (before warmup completes): r = 0, no mu, pure progressive 1b->2b RaBitQ */
		qp->epoch = 0;
		qp->r_active = false;
		qp->q_uses_mu = false;
		qp->q_dot_mu = 0.0f;
		qp->norm2_mu = 0.0f;
		qp->q_scale_top = 0.0f;
		qp->q_res_norm2 = sq->norm2_q;
		qp->q_res_ks2_norm2 = sq->ks2 * sq->norm2_q;
		HnswDistFilterRotateVecAvx2(dim, sq->q_raw, q_rot, nchunks);
		if (!HnswDistFilterQuantizeI8Avx2(q_rot, padded, nchunks1 * 256,
										  qp->q_res_i8, &qp->q_scale_res, &qp->C_q))
			return false;
		if (half_chunks1 > 0)
		{
			int32		cq05 = 0;

			for (int i = 0; i < sub05_dim; i++)
				cq05 += (int32) qp->q_res_i8[i];
			qp->C_q_05 = cq05;
		}
		else
			qp->C_q_05 = 0;
		qp->valid = true;
		return true;
	}

	qp->epoch = ep->epoch_id;
	qp->r_active = ep->r_active;
	qp->norm2_mu = ep->norm2_mu;
	{
		uint32		cslot = HnswSpectralEnsureLocalCacheAvx2(sq->dbOid, sq->relNode, dim, ep);

		if (ep->use_mu)
		{
			float		q_dot_mu;
			float		norm2_centered;

			q_dot_mu = HnswSpectralDotF32Avx2(sq->q_raw, hnsw_sp_cache_mu[cslot], dim);
			norm2_centered = sq->norm2_q - 2.0f * q_dot_mu + ep->norm2_mu;
			qp->q_dot_mu = q_dot_mu;
			qp->q_uses_mu = (norm2_centered <= sq->norm2_q && norm2_centered > 1e-20f);
			if (qp->q_uses_mu)
				HnswSpectralSubVecAvx2(sq->q_raw, hnsw_sp_cache_mu[cslot], q_work, dim);
			else
				memcpy(q_work, sq->q_raw, (Size) dim * sizeof(float));
		}
		else
		{
			qp->q_dot_mu = 0.0f;
			qp->q_uses_mu = false;
			memcpy(q_work, sq->q_raw, (Size) dim * sizeof(float));
		}

		if (ep->r_active)
		{
			float		absmax_top = 0.0f;
			float		inv_s;

			HnswSpectralProjectAndSubtractAvx2(q_work, hnsw_sp_cache_Ur[cslot], dim,
											   q_top, q_res, 0.0f, NULL);
			for (int k = 0; k < HNSW_SPECTRAL_RANK; k++)
			{
				float		av = fabsf(q_top[k]);

				if (av > absmax_top)
					absmax_top = av;
			}
		qp->q_scale_top = (absmax_top > 1e-20f) ? (absmax_top / 127.0f) : 0.0f;
		inv_s = (absmax_top > 1e-20f) ? (127.0f / absmax_top) : 0.0f;
		for (int k = 0; k < HNSW_SPECTRAL_RANK; k++)
		{
			int32		qi = (int32) lrintf(q_top[k] * inv_s);

			if (qi < -127)
				qi = -127;
			else if (qi > 127)
				qi = 127;
			qp->q_top_i8[k] = (int8) qi;
		}
	}
	else
	{
		memcpy(q_res, q_work, (Size) dim * sizeof(float));
		qp->q_scale_top = 0.0f;
	}
	}

	q_res_norm2 = HnswSpectralDotF32Avx2(q_res, q_res, dim);
	if (unlikely(q_res_norm2 <= 1e-20f))
		q_res_norm2 = 1e-20f;
	qp->q_res_norm2 = q_res_norm2;
	qp->q_res_ks2_norm2 = sq->ks2 * q_res_norm2;

	HnswDistFilterRotateVecAvx2(dim, q_res, q_rot, nchunks);
	if (!HnswDistFilterQuantizeI8Avx2(q_rot, padded, nchunks1 * 256,
									  qp->q_res_i8, &qp->q_scale_res, &qp->C_q))
		return false;
	if (half_chunks1 > 0)
	{
		int32		cq05 = 0;

		for (int i = 0; i < sub05_dim; i++)
			cq05 += (int32) qp->q_res_i8[i];
		qp->C_q_05 = cq05;
	}
	else
		qp->C_q_05 = 0;

	qp->valid = true;
	return true;
}

HNSW_DIST_FILTER_TARGET_AVX2
static void
HnswSpectralPrepareQueryAvx2(HnswDistFilterQuery *sq, const float *q_src)
{
	int			dim = (int) sq->dim;
	int			nchunks = (dim + 127) >> 7;
	int			padded = nchunks << 7;
	int			nchunks1 = (nchunks + 1) >> 1;
	int			res_bytes = nchunks1 * 32;
	HnswSpectralRelState *rel;
	const HnswSpectralEpochData *ep = NULL;
	bool		has_top = false;
	int			max_payload;
	uint8		slot_lines;

	rel = HnswSpectralGetRelState(sq->dbOid, sq->relNode, sq->dim, true);
	if (rel != NULL && rel->curr_epoch > 0)
	{
		uint32		idx = rel->active_epoch_idx;

		if (idx < HNSW_SPECTRAL_MAX_EPOCHS && rel->epochs[idx].valid)
		{
			ep = &rel->epochs[idx];
			has_top = ep->r_active;
		}
	}

	max_payload = (has_top ? HNSW_SPECTRAL_RANK : 0) + res_bytes;
	slot_lines = (uint8) ((64 + max_payload + 63) >> 6);

	memcpy(sq->q_raw, q_src, (Size) dim * sizeof(float));
	sq->nchunks = (uint16) nchunks;
	sq->nchunks1 = (uint16) nchunks1;
	sq->b1_lines = (uint8) ((res_bytes + 63) >> 6);
	sq->sub_dim = (uint16) padded;
	sq->res_nchunks1 = (uint16) nchunks1;
	sq->res_bytes = (uint16) res_bytes;
	sq->sp_max_tiers = (uint8) Min(HNSW_SPECTRAL_MAX_TIERS_LIMIT, Max(1, hnsw_spectral_max_tiers));
	HnswDistFilterSetSlotGeometry(sq, slot_lines);

	{
		uint32		ep_id = (ep != NULL && ep->valid) ? ep->epoch_id : 0U;
		uint32		qslot = ep_id % HNSW_SPECTRAL_MAX_EPOCHS;

		sq->sp_curr_epoch = ep_id;
		if (!HnswSpectralPrepareEpochAvx2(sq, ep, &sq->sp_epochs[qslot]))
			return;
	}
	sq->active = true;
}

HNSW_DIST_FILTER_TARGET_AVX2
static bool
HnswSpectralEncodeSlotAvx2(const HnswDistFilterQuery *sq, const float *x_src,
						   float norm2, HnswDistFilterSlot *slot, uint8 tier)
{
	HnswSpectralRelState *rel;
	const HnswSpectralEpochData *ep = NULL;
	float		x_work[HNSW_DIST_FILTER_MAX_DIM];
	float		x_res[HNSW_DIST_FILTER_MAX_DIM];
	float		x_rot[HNSW_DIST_FILTER_MAX_DIM];
	float		x_top[HNSW_SPECTRAL_RANK];
	int8		x_top_i8[HNSW_SPECTRAL_RANK];
	int			dim = (int) sq->dim;
	int			nchunks = (int) sq->nchunks;
	int			padded = nchunks << 7;
	bool		is_secondary = (tier > 0);
	bool		r_active = false;
	bool		uses_mu = false;
	float		dot_x_mu = 0.0f;
	float		scale_top = 0.0f;
	float		norm2_work = norm2;
	float		norm2_res;
	uint32		ep_id = 0;
	uint32		cslot = 0;
	uint8	   *res_dst;
	HnswDistFilterSlotHeader *hdr = &slot->hdr;

	if (!is_secondary)
		HnswSpectralObserveVectorAvx2(sq->dbOid, sq->relNode, sq->dim, x_src);

	rel = HnswSpectralGetRelState(sq->dbOid, sq->relNode, sq->dim, false);
	if (rel != NULL && rel->curr_epoch > 0)
	{
		uint32		idx = rel->active_epoch_idx;

		if (idx < HNSW_SPECTRAL_MAX_EPOCHS && rel->epochs[idx].valid)
			ep = &rel->epochs[idx];
	}

	if (ep != NULL && ep->valid)
	{
		int			avail_payload = ((int) sq->slot_lines << 6) - 64;

		ep_id = ep->epoch_id;
		r_active = ep->r_active && (HNSW_SPECTRAL_RANK + (int) sq->res_bytes <= avail_payload);
		cslot = HnswSpectralEnsureLocalCacheAvx2(sq->dbOid, sq->relNode, dim, ep);
		if (ep->use_mu)
		{
			float		norm2_centered;

			dot_x_mu = HnswSpectralDotF32Avx2(x_src, hnsw_sp_cache_mu[cslot], dim);
			norm2_centered = norm2 - 2.0f * dot_x_mu + ep->norm2_mu;
			uses_mu = (norm2_centered <= norm2 && norm2_centered > 1e-20f);
			if (uses_mu)
			{
				norm2_work = norm2_centered;
				HnswSpectralSubVecAvx2(x_src, hnsw_sp_cache_mu[cslot], x_work, dim);
			}
			else
				memcpy(x_work, x_src, (Size) dim * sizeof(float));
		}
		else
			memcpy(x_work, x_src, (Size) dim * sizeof(float));
	}
	else
	{
		memcpy(x_work, x_src, (Size) dim * sizeof(float));
	}

	if (r_active)
	{
		float		absmax_top = 0.0f;
		float		inv_s;

		HnswSpectralProjectAndSubtractAvx2(x_work, hnsw_sp_cache_Ur[cslot], dim,
										   x_top, NULL, 0.0f, NULL);
		for (int k = 0; k < HNSW_SPECTRAL_RANK; k++)
		{
			float		av = fabsf(x_top[k]);

			if (av > absmax_top)
				absmax_top = av;
		}
		scale_top = (absmax_top > 1e-20f) ? (absmax_top / 127.0f) : 0.0f;
		inv_s = (absmax_top > 1e-20f) ? (127.0f / absmax_top) : 0.0f;
		for (int k = 0; k < HNSW_SPECTRAL_RANK; k++)
		{
			int32		xi = (int32) lrintf(x_top[k] * inv_s);

			if (xi < -127)
				xi = -127;
			else if (xi > 127)
				xi = 127;
			x_top_i8[k] = (int8) xi;
		}
		HnswSpectralSubtractI8Avx2(x_work, hnsw_sp_cache_Ur[cslot], dim,
								   scale_top, x_top_i8, x_res);
		if (!is_secondary)
		{
			memcpy(slot->payload, x_top_i8, HNSW_SPECTRAL_RANK);
			res_dst = slot->payload + HNSW_SPECTRAL_RANK;
		}
		else
			res_dst = slot->payload;
		{
			float		sub_e = 0.0f;

			for (int k = 0; k < HNSW_SPECTRAL_RANK; k++)
			{
				float		deq = (float) x_top_i8[k] * scale_top;

				sub_e += 2.0f * x_top[k] * deq - deq * deq;
			}
			norm2_res = norm2_work - sub_e;
			if (unlikely(norm2_res <= 1e-20f))
				norm2_res = HnswSpectralDotF32Avx2(x_res, x_res, dim);
		}
	}
	else
	{
		memcpy(x_res, x_work, (Size) dim * sizeof(float));
		res_dst = slot->payload;
		norm2_res = norm2_work;
	}

	if (unlikely(norm2_res <= 1e-20f))
		return false;

	HnswDistFilterRotateVecAvx2(dim, x_res, x_rot, nchunks);
	if (is_secondary)
	{
		float		sigma = sqrtf(norm2_res / (float) padded);
		float		raw_ip = 0.0f;
		float		norm2_sub = 0.0f;
		float		c_sub;
		float		eff_c2;

		HnswSpectralPackTierPlaneAvx2(x_rot, padded, (int) sq->res_bytes,
									  sigma * 0.30f, (int) tier,
									  res_dst, &raw_ip, &norm2_sub);
		if (unlikely(raw_ip <= 1e-12f || norm2_sub <= 1.0f))
			return false;
		c_sub = raw_ip / sqrtf(norm2_res * norm2_sub);
		if (unlikely(c_sub <= 1e-6f || c_sub >= 0.999999f))
			return false;
		eff_c2 = c_sub * c_sub;
		hdr->half_norm2_x = 0.5f * norm2;
		hdr->inv_norm2_x = 0.0f;
		hdr->sp.scale_res = norm2_res / raw_ip;
		hdr->sp.err_coef_res = norm2_res * (1.0f - eff_c2) / (eff_c2 * (float) (padded - 1));
		hdr->sp.scale_top = 0.0f;
		hdr->sp.dot_x_mu = 0.0f;
		hdr->sp.norm2_res = norm2_res;
		hdr->sp.basis_epoch = (uint16) ep_id;
		hdr->sp.flags = (uint8) ((r_active ? HNSW_SPECTRAL_FLAG_R_ACTIVE : 0U) |
								 (uses_mu ? HNSW_SPECTRAL_FLAG_USES_MU : 0U));
		hdr->sp.mode_tag = (uint8) HNSW_DF_MODE_SPECTRAL_SPLIT;
		return true;
	}
	else
	{
		int			nchunks1 = (int) sq->res_nchunks1;
		int			half_chunks1 = (nchunks1 >= 4) ? (nchunks1 >> 1) : 0;
		float		raw_ip05 = 0.0f;
		float		norm2_05 = 0.0f;
		float		raw_ip1 = 0.0f;
		float		norm2_1 = 0.0f;
		float		c_sub;
		float		scale_b1;
		float		scale_05;
		float		err_coef_05;

		HnswSpectralPack1BitSplitAvx2(x_rot, padded, (int) sq->res_bytes,
									  half_chunks1, res_dst,
									  &raw_ip05, &norm2_05, &raw_ip1, &norm2_1);
		if (unlikely(raw_ip1 <= 1e-12f || norm2_1 <= 1e-20f))
			return false;
		c_sub = raw_ip1 / sqrtf(norm2_res * (float) padded);
		if (unlikely(c_sub <= 1e-6f || c_sub >= 0.999999f))
			return false;
		scale_b1 = norm2_res / raw_ip1;

		if (half_chunks1 > 0 && raw_ip05 > 1e-12f && norm2_05 > 1e-20f)
		{
			int			sub05_dim = ((half_chunks1 << 8) < padded) ? (half_chunks1 << 8) : padded;
			float		ratio = (float) padded / (float) sub05_dim;
			float		c05 = raw_ip05 / sqrtf(norm2_05 * (float) sub05_dim);
			float		eff_c2_05 = (c05 * c05) / ratio;

			if (likely(c05 > 1e-6f && c05 < 0.999999f && eff_c2_05 > 1e-8f))
			{
				scale_05 = (norm2_05 / raw_ip05) * ratio;
				err_coef_05 = norm2_res * (1.0f - eff_c2_05) / (eff_c2_05 * (float) (sub05_dim - 1));
			}
			else
			{
				scale_05 = scale_b1;
				err_coef_05 = ((float) padded * scale_b1 * scale_b1 - norm2_res) / (float) (padded - 1);
			}
		}
		else
		{
			scale_05 = scale_b1;
			err_coef_05 = ((float) padded * scale_b1 * scale_b1 - norm2_res) / (float) (padded - 1);
		}

		hdr->half_norm2_x = 0.5f * norm2;
		hdr->inv_norm2_x = scale_05;
		hdr->sp.scale_res = scale_b1;
		hdr->sp.err_coef_res = err_coef_05;
		hdr->sp.scale_top = scale_top;
		hdr->sp.dot_x_mu = dot_x_mu;
		hdr->sp.norm2_res = norm2_res;
		hdr->sp.basis_epoch = (uint16) ep_id;
		hdr->sp.flags = (uint8) ((r_active ? HNSW_SPECTRAL_FLAG_R_ACTIVE : 0U) |
								 (uses_mu ? HNSW_SPECTRAL_FLAG_USES_MU : 0U));
		hdr->sp.mode_tag = (uint8) HNSW_DF_MODE_SPECTRAL_SPLIT;
		return true;
	}
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline int32
HnswSpectralDotI8_32Avx2(const int8 *a, const int8 *b)
{
	__m256i		va = _mm256_loadu_si256((const __m256i *) a);
	__m256i		vb = _mm256_loadu_si256((const __m256i *) b);
	__m256i		sign_a = _mm256_sign_epi8(va, va); /* |a| */
	__m256i		sign_b = _mm256_sign_epi8(vb, va); /* b * sign(a) */
	__m256i		p16 = _mm256_maddubs_epi16(sign_a, sign_b);
	__m256i		p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
	__m128i		s128 = _mm_add_epi32(_mm256_castsi256_si128(p32),
									 _mm256_extracti128_si256(p32, 1));

	s128 = _mm_hadd_epi32(s128, s128);
	s128 = _mm_hadd_epi32(s128, s128);
	return _mm_cvtsi128_si32(s128);
}

HNSW_DIST_FILTER_TARGET_AVX2
static int
HnswSpectralEvalCandAvx2(HnswDistFilterQuery *sq, int32 slot_idx,
						 BlockNumber blkno, OffsetNumber offno,
						 float half_q_minus_max, HnswDistFilterStage1State *st)
{
	HnswDistFilterSlot *slot = HnswDistFilterGetSlot(sq, slot_idx);
	HnswDistFilterSlotHeader *hdr = &slot->hdr;
	uint64		s1;
	uint64		s2;
	uint64		blk_gen;
	uint64		cur_gen;
	uint32		bg_idx;
	pg_atomic_uint64 *bg_ptr;
	float		half_norm2_x;
	float		scale_05;
	float		scale_res;
	float		err_coef_05;
	float		scale_top;
	float		dot_x_mu;
	float		norm2_res;
	uint16		basis_epoch;
	uint8		flags;
	const HnswSpectralQueryEpoch *qp = NULL;
	int32		dot_top = 0;
	int32		dot_b1;
	int			nchunks1;
	int			half_chunks1;
	int			padded = (int) sq->nchunks << 7;
	const uint8 *res_ptr;
	float		res_est;
	float		top_est;
	float		mu_term;
	float		mu_plus_top;
	float		dot_est;
	float		target_dot;
	float		margin;
	float		cos2;
	float		one_minus_cos2;
	float		err_coef_b1;
	float		sigma2;

	s1 = pg_atomic_read_u64(&hdr->seq);
	if (unlikely((s1 & 1ULL) != 0))
		return 0;
	pg_read_barrier();
	if (unlikely(hdr->dbOid != sq->dbOid || hdr->relNode != sq->relNode ||
				 hdr->blkno != blkno || hdr->offno != offno ||
				 hdr->dim != sq->dim || hdr->sp.mode_tag != (uint8) HNSW_DF_MODE_SPECTRAL_SPLIT))
		return 0;
	blk_gen = hdr->blk_gen;
	half_norm2_x = hdr->half_norm2_x;
	scale_05 = hdr->inv_norm2_x;
	scale_res = hdr->sp.scale_res;
	err_coef_05 = hdr->sp.err_coef_res;
	scale_top = hdr->sp.scale_top;
	dot_x_mu = hdr->sp.dot_x_mu;
	norm2_res = hdr->sp.norm2_res;
	basis_epoch = hdr->sp.basis_epoch;
	flags = hdr->sp.flags;

	{
		uint32		qslot = (uint32) basis_epoch % HNSW_SPECTRAL_MAX_EPOCHS;
		HnswSpectralQueryEpoch *qcand = &sq->sp_epochs[qslot];

		if (likely(qcand->valid && qcand->epoch == (uint32) basis_epoch))
		{
			qp = qcand;
		}
		else
		{
			const HnswSpectralEpochData *ep = NULL;

			if (basis_epoch > 0)
			{
				HnswSpectralRelState *rel = HnswSpectralGetRelState(sq->dbOid, sq->relNode, sq->dim, false);

				if (rel != NULL)
				{
					for (int i = 0; i < HNSW_SPECTRAL_MAX_EPOCHS; i++)
					{
						if (rel->epochs[i].valid && rel->epochs[i].epoch_id == (uint32) basis_epoch)
						{
							ep = &rel->epochs[i];
							break;
						}
					}
				}
				if (ep == NULL)
					return 0;	/* Epoch retired -> treat as miss and refresh slot */
			}
			if (!HnswSpectralPrepareEpochAvx2(sq, ep, qcand))
				return 0;
			qp = qcand;
		}
	}

	bg_idx = HnswDistFilterBlkGenIdx(sq->rel_hash, blkno);
	bg_ptr = &hnsw_dist_filter_blk_gen[bg_idx];
	__builtin_prefetch(bg_ptr, 0, 3);

	if ((flags & HNSW_SPECTRAL_FLAG_R_ACTIVE) != 0 && qp->r_active)
	{
		dot_top = HnswSpectralDotI8_32Avx2(qp->q_top_i8, (const int8 *) slot->payload);
		res_ptr = slot->payload + HNSW_SPECTRAL_RANK;
	}
	else
		res_ptr = slot->payload;

	top_est = ((flags & HNSW_SPECTRAL_FLAG_R_ACTIVE) != 0 && qp->r_active)
		? (qp->q_scale_top * scale_top * (float) dot_top)
		: 0.0f;
	{
		bool		x_uses_mu = ((flags & HNSW_SPECTRAL_FLAG_USES_MU) != 0);

		mu_term = (qp->q_uses_mu ? dot_x_mu : 0.0f) +
			(x_uses_mu ? qp->q_dot_mu : 0.0f) -
			((qp->q_uses_mu && x_uses_mu) ? qp->norm2_mu : 0.0f);
	}
	mu_plus_top = mu_term + top_est;
	target_dot = sq->is_l2 ? (half_q_minus_max + half_norm2_x) : half_q_minus_max;

	nchunks1 = (int) qp->res_nchunks1;
	half_chunks1 = (int) qp->half_chunks1;
	if (half_chunks1 > 0)
	{
		int32		dot_05 = hnsw_dist_filter_cpu_vnni
			? HnswDistFilterDot1BitPlaneVnni(qp->q_res_i8, res_ptr, half_chunks1)
			: HnswDistFilterDot1BitPlaneAvx2(qp->q_res_i8, res_ptr, half_chunks1);
		float		res_est_05 = qp->q_scale_res * (float) ((dot_05 << 1) - qp->C_q_05) * scale_05;
		float		margin_05 = target_dot - (mu_plus_top + res_est_05);

		if (margin_05 > 0.0f)
		{
			float		cos2_05 = (res_est_05 * res_est_05) / (qp->q_res_norm2 * norm2_res + 1e-20f);
			float		omc05 = 1.0f - cos2_05;
			float		sigma2_05;

			if (omc05 < 0.05f)
				omc05 = 0.05f;
			sigma2_05 = qp->q_res_ks2_norm2 * err_coef_05 * omc05;
			if (margin_05 * margin_05 >= sigma2_05)
			{
				pg_read_barrier();
				s2 = pg_atomic_read_u64(&hdr->seq);
				cur_gen = pg_atomic_read_u64(bg_ptr);
				if (unlikely(s1 != s2 || (cur_gen & UINT64CONST(0xFFFF)) != 0 || cur_gen != blk_gen))
					return 0;
				return 1;
			}
		}

		{
			int32		dot_rest = hnsw_dist_filter_cpu_vnni
				? HnswDistFilterDot1BitPlaneVnni(qp->q_res_i8 + (half_chunks1 << 8),
												 res_ptr + (half_chunks1 << 5),
												 nchunks1 - half_chunks1)
				: HnswDistFilterDot1BitPlaneAvx2(qp->q_res_i8 + (half_chunks1 << 8),
												 res_ptr + (half_chunks1 << 5),
												 nchunks1 - half_chunks1);

			dot_b1 = dot_05 + dot_rest;
		}
	}
	else
	{
		dot_b1 = hnsw_dist_filter_cpu_vnni
			? HnswDistFilterDot1BitPlaneVnni(qp->q_res_i8, res_ptr, nchunks1)
			: HnswDistFilterDot1BitPlaneAvx2(qp->q_res_i8, res_ptr, nchunks1);
	}

	pg_read_barrier();
	s2 = pg_atomic_read_u64(&hdr->seq);
	cur_gen = pg_atomic_read_u64(bg_ptr);
	if (unlikely(s1 != s2 || (cur_gen & UINT64CONST(0xFFFF)) != 0 || cur_gen != blk_gen))
		return 0;

	res_est = qp->q_scale_res * (float) ((dot_b1 << 1) - qp->C_q) * scale_res;
	dot_est = mu_plus_top + res_est;
	margin = target_dot - dot_est;
	err_coef_b1 = ((float) padded * scale_res * scale_res - norm2_res) / (float) (padded - 1);
	if (err_coef_b1 < 0.0f)
		err_coef_b1 = 0.0f;

	cos2 = (res_est * res_est) / (qp->q_res_norm2 * norm2_res + 1e-20f);
	one_minus_cos2 = 1.0f - cos2;
	if (one_minus_cos2 < 0.05f)
		one_minus_cos2 = 0.05f;
	sigma2 = qp->q_res_ks2_norm2 * err_coef_b1 * one_minus_cos2;

	if (margin <= 0.0f)
	{
		if (margin * margin >= 1.5f * sigma2)
		{
			st->needs_upgrade = ((uint32) basis_epoch < sq->sp_curr_epoch);
			return 2;
		}
	}
	else if (margin * margin >= sigma2)
	{
		return 1;
	}

	st->seq = s1;
	st->blk_gen = blk_gen;
	st->blkno = blkno;
	st->offno = offno;
	st->bg_idx = (uint16) bg_idx;
	st->sp_basis_epoch = basis_epoch;
	st->dot_b3 = dot_b1;
	st->half_norm2_x = half_norm2_x;
	st->sp_mu_plus_top = mu_plus_top;
	st->sp_norm2_res = norm2_res;
	st->needs_upgrade = ((uint32) basis_epoch < sq->sp_curr_epoch);
	return 3;
}

HNSW_DIST_FILTER_TARGET_AVX2
static int
HnswSpectralEvalTierAvx2(HnswDistFilterQuery *sq, HnswDistFilterStage1State *st,
						 uint8 tier, float half_q_minus_max)
{
	static const float centers[4] = {0.5f, 1.5f, 3.5f, 7.5f};
	HnswDistFilterSlot *l2_slot = HnswDistFilterGetSlot(sq, st->l2_slot_idx);
	HnswDistFilterSlotHeader *l2_hdr = &l2_slot->hdr;
	uint64		l2_s1 = pg_atomic_read_u64(&l2_hdr->seq);
	uint64		l2_s2;
	uint64		cur_gen;
	float		l2_scale_res;
	float		l2_err_coef;
	const HnswSpectralQueryEpoch *qp;
	int32		dot_bt;
	int32		dot_t;
	float		center;
	float		res_est_t;
	float		dot_est;
	float		target_dot;
	float		margin;
	float		cos2;
	float		one_minus_cos2;
	float		sigma2;
	bool		has_next_tier;

	if (unlikely((l2_s1 & 1ULL) != 0))
		return 0;
	pg_read_barrier();
	if (unlikely(l2_hdr->dbOid != sq->dbOid || l2_hdr->relNode != sq->relNode ||
				 l2_hdr->blkno != st->blkno || l2_hdr->offno != st->offno ||
				 l2_hdr->dim != (sq->dim | HnswDistFilterTierFlag(tier)) ||
				 l2_hdr->blk_gen != st->blk_gen ||
				 l2_hdr->sp.mode_tag != (uint8) HNSW_DF_MODE_SPECTRAL_SPLIT ||
				 l2_hdr->sp.basis_epoch != st->sp_basis_epoch))
		return 0;

	l2_scale_res = l2_hdr->sp.scale_res;
	l2_err_coef = l2_hdr->sp.err_coef_res;
	qp = &sq->sp_epochs[(uint32) st->sp_basis_epoch % HNSW_SPECTRAL_MAX_EPOCHS];
	if (unlikely(!qp->valid || qp->epoch != (uint32) st->sp_basis_epoch))
		return 0;

	dot_bt = hnsw_dist_filter_cpu_vnni
		? HnswDistFilterDot1BitPlaneVnni(qp->q_res_i8, l2_slot->payload, (int) qp->res_nchunks1)
		: HnswDistFilterDot1BitPlaneAvx2(qp->q_res_i8, l2_slot->payload, (int) qp->res_nchunks1);

	pg_read_barrier();
	l2_s2 = pg_atomic_read_u64(&l2_hdr->seq);
	cur_gen = pg_atomic_read_u64(&hnsw_dist_filter_blk_gen[st->bg_idx]);
	if (unlikely(l2_s1 != l2_s2 || (cur_gen & UINT64CONST(0xFFFF)) != 0 || cur_gen != st->blk_gen))
		return 0;

	HnswDistFilterMarkRef(st->l2_slot_idx);
	dot_t = (st->dot_b3 << 1) + dot_bt;
	st->dot_b3 = dot_t;
	center = centers[tier & 3U];
	res_est_t = qp->q_scale_res * ((float) dot_t - center * (float) qp->C_q) * l2_scale_res;
	dot_est = st->sp_mu_plus_top + res_est_t;
	target_dot = sq->is_l2 ? (half_q_minus_max + st->half_norm2_x) : half_q_minus_max;
	margin = target_dot - dot_est;
	has_next_tier = ((int) tier + 1 < (int) sq->sp_max_tiers);

	if (!has_next_tier && margin <= 0.0f)
		return 2;

	cos2 = (res_est_t * res_est_t) / (qp->q_res_norm2 * st->sp_norm2_res + 1e-20f);
	one_minus_cos2 = 1.0f - cos2;
	if (one_minus_cos2 < 0.05f)
		one_minus_cos2 = 0.05f;
	sigma2 = qp->q_res_ks2_norm2 * l2_err_coef * one_minus_cos2;

	if (margin <= 0.0f)
		return (margin * margin >= 1.5f * sigma2) ? 2 : 3;

	if (margin * margin >= sigma2)
		return 1;

	return has_next_tier ? 3 : 2;
}

static const HnswDistFilterOps hnsw_df_ops_table[] = {
	[HNSW_DF_MODE_BITPLANE] = {
		.mode = HNSW_DF_MODE_BITPLANE,
		.name = "bitplane",
		.prepare_query = NULL,
		.encode_slot = NULL,
		.prefetch_payload = NULL,
		.eval_cand = NULL,
		.eval_tier = NULL
	},
	[HNSW_DF_MODE_RABITQ_1B] = {
		.mode = HNSW_DF_MODE_RABITQ_1B,
		.name = "rabitq",
		.prepare_query = HnswRabitqPrepareQueryAvx2,
		.encode_slot = HnswRabitqEncodeSlotAvx2,
		.prefetch_payload = HnswDistFilterPrefetchSingleTier,
		.eval_cand = HnswRabitqEvalCandAvx2,
		.eval_tier = NULL
	},
	[HNSW_DF_MODE_RABITQ_SSD] = {
		.mode = HNSW_DF_MODE_RABITQ_SSD,
		.name = "rabitq_ssd",
		.prepare_query = HnswRabitqPrepareQueryAvx2,
		.encode_slot = HnswRabitqEncodeSlotAvx2,
		.prefetch_payload = HnswDistFilterPrefetchSingleTier,
		.eval_cand = HnswRabitqEvalCandAvx2,
		.eval_tier = NULL
	},
	[HNSW_DF_MODE_EXRABITQ_2B] = {
		.mode = HNSW_DF_MODE_EXRABITQ_2B,
		.name = "exrabitq_2b",
		.prepare_query = HnswExRabitqPrepareQueryAvx2,
		.encode_slot = HnswExRabitqEncodeSlotAvx2,
		.prefetch_payload = HnswDistFilterPrefetchSingleTier,
		.eval_cand = HnswExRabitqEvalCandAvx2,
		.eval_tier = NULL
	},
	[HNSW_DF_MODE_EXRABITQ_4B] = {
		.mode = HNSW_DF_MODE_EXRABITQ_4B,
		.name = "exrabitq_4b",
		.prepare_query = HnswExRabitqPrepareQueryAvx2,
		.encode_slot = HnswExRabitqEncodeSlotAvx2,
		.prefetch_payload = HnswDistFilterPrefetchSingleTier,
		.eval_cand = HnswExRabitqEvalCandAvx2,
		.eval_tier = NULL
	},
	[HNSW_DF_MODE_SPECTRAL_SPLIT] = {
		.mode = HNSW_DF_MODE_SPECTRAL_SPLIT,
		.name = "spectral_split",
		.prepare_query = HnswSpectralPrepareQueryAvx2,
		.encode_slot = HnswSpectralEncodeSlotAvx2,
		.prefetch_payload = HnswDistFilterPrefetchSingleTier,
		.eval_cand = HnswSpectralEvalCandAvx2,
		.eval_tier = HnswSpectralEvalTierAvx2
	}
};
#endif

const HnswDistFilterOps *
HnswDistFilterOpsGet(HnswDistFilterMode mode)
{
#ifdef HNSW_DIST_FILTER_CAN_AVX2
	if ((int) mode >= 0 && (int) mode < (int) lengthof(hnsw_df_ops_table))
		return &hnsw_df_ops_table[(int) mode];
#endif
	return NULL;
}

void
HnswDistFilterPrepareQuery(HnswDistFilterQuery *sq,
						   Oid dbOid, RelFileNumber relNode,
						   bool is_l2, bool is_halfvec,
						   const Vector *queryVec)
{
#ifdef HNSW_DIST_FILTER_CAN_AVX2
	if (likely(hnsw_dist_filter_cpu_ok))
	{
		HnswDistFilterPrepareQueryAvx2(sq, dbOid, relNode, is_l2, is_halfvec, queryVec);
		return;
	}
#endif
	sq->active = false;
}

void
HnswDistFilterInsert(const HnswDistFilterQuery *sq,
					 BlockNumber blkno, OffsetNumber offno,
					 void *entry_ptr, uint64 opt_ver,
					 uint8 tier,
					 const void *x_vec)
{
#ifdef HNSW_DIST_FILTER_CAN_AVX2
	if (likely(hnsw_dist_filter_cpu_ok))
		HnswDistFilterInsertAvx2(sq, blkno, offno, entry_ptr, opt_ver, true, tier, x_vec);
#endif
}

void
HnswDistFilterInsertPinned(const HnswDistFilterQuery *sq,
						   BlockNumber blkno, OffsetNumber offno,
						   uint8 tier,
						   const void *x_vec)
{
#ifdef HNSW_DIST_FILTER_CAN_AVX2
	if (likely(hnsw_dist_filter_cpu_ok))
		HnswDistFilterInsertAvx2(sq, blkno, offno, NULL, 0, false, tier, x_vec);
#endif
}
