/*
 * Lockless blk_gen + Calico-validated Dimension-Inverse Two-Tier Split Bit-Plane
 * [Tier L1: Base (b3+b2 for <=2048d, b3 for >2048d) | Tier L2: On-Uncertainty Refinement (lo2 for <=2048d, b2 for >2048d)]
 * RaBitQ distance filter cache (256d..4096d, vector & halfvec, in-memory & OOM adaptive).
 */
#include "postgres.h"

#include <math.h>
#ifdef __x86_64__
#include <cpuid.h>
#endif

#include "calico_internal.h"
#include "hnswdistfilter.h"
#include "hnswmorphcache.h"
#include "vector_simd.h"
#include "miscadmin.h"
#include "storage/bufmgr.h"
#include "storage/ipc.h"
#include "storage/lwlock.h"
#include "storage/shmem.h"

StaticAssertDecl(sizeof(HnswDistFilterBucketTags) == 192,
				 "HnswDistFilterBucketTags must occupy three 64B cache lines");
StaticAssertDecl(sizeof(HnswDistFilterArenaLine) == 64,
				 "HnswDistFilterArenaLine must occupy one 64B cache line");
StaticAssertDecl(sizeof(HnswDistFilterSlotHeader) == 64,
				 "HnswDistFilterSlotHeader must occupy one 64B cache line");

bool		hnsw_enable_dist_filter = true;
bool		hnsw_enable_morphcache = true;
int			hnsw_dist_filter_mode = HNSW_DF_MODE_BITPLANE;
int			hnsw_morphcache_max_tiers = 2;
int			hnsw_morph_cache_size = -1;
bool		hnsw_dist_filter_cpu_ok = false;
bool		hnsw_dist_filter_cpu_vnni = false;
HnswDistFilterBucketTags *hnsw_dist_filter_tags = NULL;
HnswDistFilterArenaLine *hnsw_dist_filter_arena = NULL;
pg_atomic_uint64 *hnsw_dist_filter_blk_gen = NULL;
pg_atomic_uint32 *hnsw_dist_filter_clock = NULL;
pg_atomic_uint32 *hnsw_dist_filter_group_mode = NULL;
uint32		hnsw_dist_filter_buckets = 0;
char	   *hnsw_dist_filter_bulk_base = NULL;
Size		hnsw_dist_filter_bulk_bytes = 0;
HnswMorphCacheCtrl *hnsw_morphcache_ctrl = NULL;
HnswDistFilterStats hnsw_dist_filter_stats = {0};

static LWLock *hnsw_cache_layout_lock = NULL;

typedef struct HnswSpectralEpochData
{
	uint32		epoch_id;
	bool		valid;
	bool		r_active;
	bool		use_mu;
	uint8		num_pca_blocks;
	bool		block0_i8;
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

	if ((!hnsw_enable_dist_filter && !hnsw_enable_morphcache) || hnsw_morph_cache_size == 0)
		return 0;

	if (hnsw_morph_cache_size < 0)
		budget = ((Size) NBuffers * (Size) BLCKSZ) / 5U; /* ~20% of shared_buffers */
	else
		budget = (Size) hnsw_morph_cache_size << 20;

	buckets = budget / per_bucket;
	if (buckets == 0)
		return 0;
	if (buckets > max_buckets)
		buckets = max_buckets;

	return (uint32) buckets;
}

static inline Size
HnswDistFilterAlign64(Size s)
{
	return (s + 63U) & ~(Size) 63U;
}

static inline Size
HnswDistFilterBulkBytes(uint32 buckets)
{
	Size		sz = mul_size((Size) buckets, sizeof(HnswDistFilterBucketTags));

	sz = add_size(sz, mul_size((Size) buckets * HNSW_DIST_FILTER_GROUP_LINES,
							   sizeof(HnswDistFilterArenaLine)));
	sz = add_size(sz, mul_size((Size) buckets, sizeof(pg_atomic_uint32)));
	sz = add_size(sz, mul_size((Size) buckets, sizeof(pg_atomic_uint32)));
	return sz;
}

Size
HnswDistFilterShmemSize(void)
{
	uint32		buckets = HnswDistFilterResolveBuckets();
	Size		sz = 0;

	if (buckets == 0)
		return 0;

	sz = 64;
	sz = add_size(sz, HnswDistFilterAlign64(sizeof(HnswMorphCacheCtrl)));
	sz = add_size(sz, HnswDistFilterAlign64(mul_size((Size) HNSW_DIST_FILTER_BLKGEN_BUCKETS,
													 sizeof(pg_atomic_uint64))));
	sz = add_size(sz, HnswDistFilterAlign64(mul_size((Size) HNSW_SPECTRAL_MAX_RELS,
													 sizeof(HnswSpectralRelState))));
	sz = add_size(sz, HnswDistFilterAlign64(HnswDistFilterBulkBytes(buckets)));
	/* Extra 4KB readable tail guard past MorphCache end for safe SIMD over-reads */
	sz = add_size(sz, (Size) HNSW_MORPHCACHE_TAIL_GUARD_BYTES);
	return sz;
}

void
HnswDistFilterShmemRequest(void)
{
	Size		sz = HnswDistFilterShmemSize();

	if (sz > 0)
	{
		RequestAddinShmemSpace(sz);
		RequestNamedLWLockTranche("HnswMorphCache", 1);
	}
}

void
HnswDistFilterShmemStartup(void)
{
	Size		sz;
	bool		found;
	char	   *base;
	char	   *ptr;
	uint32		buckets;
	Size		ctrl_sz;
	Size		bg_sz;
	Size		sp_sz;
	Size		bulk_sz;

#ifdef HNSW_DIST_FILTER_CAN_AVX2
	hnsw_dist_filter_cpu_ok = __builtin_cpu_supports("avx2") &&
		__builtin_cpu_supports("fma") &&
		__builtin_cpu_supports("f16c");
	hnsw_dist_filter_cpu_vnni = false;
	if (hnsw_dist_filter_cpu_ok)
	{
		unsigned int eax = 0,
					ebx = 0,
					ecx = 0,
					edx = 0;

		if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) && eax >= 1)
		{
			if (__get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx))
				hnsw_dist_filter_cpu_vnni = ((eax & (1U << 4)) != 0);
		}
	}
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
		hnsw_dist_filter_bulk_base = NULL;
		hnsw_dist_filter_bulk_bytes = 0;
		hnsw_morphcache_ctrl = NULL;
		hnsw_cache_layout_lock = NULL;
		hnsw_dist_filter_buckets = 0;
		return;
	}

	ctrl_sz = HnswDistFilterAlign64(sizeof(HnswMorphCacheCtrl));
	bg_sz = HnswDistFilterAlign64((Size) HNSW_DIST_FILTER_BLKGEN_BUCKETS * sizeof(pg_atomic_uint64));
	sp_sz = HnswDistFilterAlign64((Size) HNSW_SPECTRAL_MAX_RELS * sizeof(HnswSpectralRelState));
	bulk_sz = HnswDistFilterBulkBytes(buckets);

	base = (char *) ShmemInitStruct("hnsw dist filter cache", sz, &found);
	ptr = (char *) (((uintptr_t) base + 63U) & ~(uintptr_t) 63U);

	/* Fixed prefix: never overwritten on dynamic layout switch */
	hnsw_morphcache_ctrl = (HnswMorphCacheCtrl *) ptr;
	ptr += ctrl_sz;
	hnsw_dist_filter_blk_gen = (pg_atomic_uint64 *) ptr;
	ptr += bg_sz;
	hnsw_spectral_rels = (HnswSpectralRelState *) ptr;
	ptr += sp_sz;

	/* Reusable bulk arena shared by DistFilter and MorphCache (0 extra RAM) */
	hnsw_dist_filter_bulk_base = ptr;
	hnsw_dist_filter_bulk_bytes = bulk_sz;

	hnsw_dist_filter_tags = (HnswDistFilterBucketTags *) ptr;
	hnsw_dist_filter_arena = (HnswDistFilterArenaLine *) (
		ptr + (Size) buckets * sizeof(HnswDistFilterBucketTags));
	hnsw_dist_filter_clock = (pg_atomic_uint32 *) (
		(char *) hnsw_dist_filter_arena +
		(Size) buckets * HNSW_DIST_FILTER_GROUP_LINES * sizeof(HnswDistFilterArenaLine));
	hnsw_dist_filter_group_mode = (pg_atomic_uint32 *) (
		(char *) hnsw_dist_filter_clock +
		(Size) buckets * sizeof(pg_atomic_uint32));
	hnsw_dist_filter_buckets = buckets;
	hnsw_cache_layout_lock = &(GetNamedLWLockTranche("HnswMorphCache"))->lock;

	if (!found)
	{
		memset(hnsw_morphcache_ctrl, 0, ctrl_sz);
		SpinLockInit(&hnsw_morphcache_ctrl->ring_lock);
		SpinLockInit(&hnsw_morphcache_ctrl->ctrl_lock);
		pg_atomic_init_u32(&hnsw_morphcache_ctrl->active_layout, HNSW_CACHE_LAYOUT_UNINIT);
		pg_atomic_init_u32(&hnsw_morphcache_ctrl->layout_epoch, 1);
		pg_atomic_init_u32(&hnsw_morphcache_ctrl->ewma_code_hit_q16, 0);
		pg_atomic_init_u32(&hnsw_morphcache_ctrl->ewma_adj_hit_q16, 65536);
		pg_atomic_init_u32(&hnsw_morphcache_ctrl->target_tier, HNSW_MORPHCACHE_TIER_L1);
		pg_atomic_init_u32(&hnsw_morphcache_ctrl->avg_adj_bytes, 120);
		pg_atomic_init_u32(&hnsw_morphcache_ctrl->ring_wrapped, 0);
		pg_atomic_init_u64(&hnsw_morphcache_ctrl->head_off, 0);
		pg_atomic_init_u64(&hnsw_morphcache_ctrl->tail_off, 0);
		pg_atomic_init_u64(&hnsw_morphcache_ctrl->queries_completed, 0);

		/*
		 * Leave blk_gen, spectral_rels, and bulk_base untouched at postmaster
		 * startup: ShmemInitStruct allocates from demand-zeroed anonymous shared
		 * memory, so low-dimensional workloads (< 256d) pay zero physical RSS.
		 */
	}
}

bool
HnswDistFilterAcquireLayout(bool want_morphcache, int dim)
{
	uint32		want = want_morphcache ? HNSW_CACHE_LAYOUT_MORPHCACHE : HNSW_CACHE_LAYOUT_DIST_FILTER;

	if (unlikely(hnsw_morphcache_ctrl == NULL ||
				 hnsw_cache_layout_lock == NULL ||
				 hnsw_dist_filter_bulk_base == NULL ||
				 hnsw_dist_filter_bulk_bytes == 0))
		return false;

	for (;;)
	{
		LWLockAcquire(hnsw_cache_layout_lock, LW_SHARED);
		if (likely(pg_atomic_read_u32(&hnsw_morphcache_ctrl->active_layout) == want))
		{
			if (want_morphcache && unlikely(hnsw_morphcache_ctrl->dir_sets == 0 ||
											 hnsw_morphcache_ctrl->ring_cap < 16384))
			{
				LWLockRelease(hnsw_cache_layout_lock);
				return false;
			}
			return true;
		}
		LWLockRelease(hnsw_cache_layout_lock);

		LWLockAcquire(hnsw_cache_layout_lock, LW_EXCLUSIVE);
		{
			uint32		prev = pg_atomic_read_u32(&hnsw_morphcache_ctrl->active_layout);

			if (prev != want)
			{
				bool		need_zero = (prev != HNSW_CACHE_LAYOUT_UNINIT);

				if (want_morphcache)
					HnswMorphCacheInitLayoutLocked(dim, need_zero);
				else if (need_zero)
					memset(hnsw_dist_filter_bulk_base, 0, hnsw_dist_filter_bulk_bytes);

				pg_write_barrier();
				pg_atomic_write_u32(&hnsw_morphcache_ctrl->active_layout, want);
				(void) pg_atomic_fetch_add_u32(&hnsw_morphcache_ctrl->layout_epoch, 1U);
			}
		}
		LWLockRelease(hnsw_cache_layout_lock);
	}
}

void
HnswDistFilterReleaseLayout(void)
{
	if (likely(hnsw_cache_layout_lock != NULL))
		LWLockRelease(hnsw_cache_layout_lock);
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
	sq->is_ring = false;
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
				  sq->filter_mode != HNSW_DF_MODE_MORPHCACHE) ||
				 (tier > 1 && sq->filter_mode != HNSW_DF_MODE_MORPHCACHE) ||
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
		uint32		clk1 = pg_atomic_read_u32(&hnsw_dist_filter_clock[b1]);
		uint32		clk2 = (b2 != b1) ? pg_atomic_read_u32(&hnsw_dist_filter_clock[b2]) : 0;
		uint32		l2_cnt1 = 0;
		uint32		l2_cnt2 = 0;
		int			l2_cold1 = -1;
		int			l2_cold2 = -1;
		int			l1_cold1 = -1;
		int			l1_cold2 = -1;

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
			if ((cand->hdr.dim & HNSW_DIST_FILTER_TIER_MASK) != 0)
			{
				l2_cnt1++;
				if (l2_victim1 < 0)
					l2_victim1 = (int) w;
				if (l2_cold1 < 0 && (clk1 & (1U << w)) == 0)
					l2_cold1 = (int) w;
			}
			else if (l1_cold1 < 0 && (clk1 & (1U << w)) == 0)
			{
				l1_cold1 = (int) w;
			}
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
				if ((cand->hdr.dim & HNSW_DIST_FILTER_TIER_MASK) != 0)
				{
					l2_cnt2++;
					if (l2_victim2 < 0)
						l2_victim2 = (int) w;
					if (l2_cold2 < 0 && (clk2 & (1U << w)) == 0)
						l2_cold2 = (int) w;
				}
				else if (l1_cold2 < 0 && (clk2 & (1U << w)) == 0)
				{
					l1_cold2 = (int) w;
				}
			}
		}
		if (victim < 0)
		{
			static uint32 miss_ctr = 0;
			uint32		m = miss_ctr++;
			uint32		l2_cap = Max(1U, nways / 6U);

			if (!is_l2_tier && (m & 7U) != 0)
				return;

			/*
			 * Under OOM pressure (both candidate groups full), allow Tier L2+
			 * refinement slots to claim up to a bounded quota (nways / 6) by
			 * evicting only CLOCK-cold (ref=0) Tier L1 slots, then recycle
			 * existing L2+ slots. Conversely, Tier L1 only prefers evicting
			 * cold over-cap L2+ slots before sweeping CLOCK.
			 */
			if (is_l2_tier)
			{
				uint64		ch = hnsw_dist_filter_stats.cache_hits;
				uint64		pb3 = hnsw_dist_filter_stats.pruned_b3;
				bool		allow_evict_l1 = (ch >= 10000ULL && pb3 * 100ULL < ch * 65ULL);

				if (allow_evict_l1 && l2_cnt1 < l2_cap && l1_cold1 >= 0)
				{
					target_b = b1;
					victim = l1_cold1;
				}
				else if (allow_evict_l1 && b2 != b1 && l2_cnt2 < l2_cap && l1_cold2 >= 0)
				{
					target_b = b2;
					victim = l1_cold2;
				}
				else if (l2_cold1 >= 0)
				{
					target_b = b1;
					victim = l2_cold1;
				}
				else if (l2_cold2 >= 0)
				{
					target_b = b2;
					victim = l2_cold2;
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
					if (allow_evict_l1 && l2_cnt1 < l2_cap)
						(void) pg_atomic_fetch_and_u32(&hnsw_dist_filter_clock[b1],
													   ~(1U << (m % nways)));
					return;
				}
			}
			else if (l2_cold1 >= 0 && l2_cnt1 >= l2_cap)
			{
				target_b = b1;
				victim = l2_cold1;
			}
			else if (l2_cold2 >= 0 && l2_cnt2 >= l2_cap)
			{
				target_b = b2;
				victim = l2_cold2;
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
 *   5. morphcache (Robust MorphCache: r=32 int8 + 0.5b/1b residual)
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

/* --- Robust MorphCache (r=32 int8 + 0.5b/1b residual + Vitter Reservoir + Energy/Mean Gates) --- */

static float hnsw_sp_Q[HNSW_SPECTRAL_RANK][HNSW_DIST_FILTER_MAX_DIM];
static float hnsw_sp_Y[HNSW_SPECTRAL_RANK][HNSW_DIST_FILTER_MAX_DIM];
static float hnsw_sp_mu[HNSW_DIST_FILTER_MAX_DIM];
static float hnsw_sp_row[HNSW_DIST_FILTER_MAX_DIM];

static Oid hnsw_sp_cache_db[HNSW_SPECTRAL_MAX_EPOCHS] = {0};
static RelFileNumber hnsw_sp_cache_rel[HNSW_SPECTRAL_MAX_EPOCHS] = {0};
static uint32 hnsw_sp_cache_epoch[HNSW_SPECTRAL_MAX_EPOCHS] = {0};
static int hnsw_sp_cache_stride[HNSW_SPECTRAL_MAX_EPOCHS] = {0};
static float hnsw_sp_cache_mu[HNSW_SPECTRAL_MAX_EPOCHS][HNSW_DIST_FILTER_MAX_DIM];
/* Contiguous conflict-free basis storage: stride = ((dim + 7) & ~7) + 8 avoids 4KB L1D set conflicts */
static float hnsw_sp_cache_Ur[HNSW_SPECTRAL_MAX_EPOCHS][HNSW_SPECTRAL_RANK * (HNSW_DIST_FILTER_MAX_DIM + 16)];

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
static inline uint16
HnswSpectralF32ToFp16BitsAvx2(float v)
{
	return (uint16) _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(v), _MM_FROUND_TO_NEAREST_INT), 0);
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline float
HnswSpectralFp16BitsToF32Avx2(uint16 bits)
{
	return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) bits)));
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
		dst[i] = HnswSpectralFp16BitsToF32Avx2(src[i]);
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
		dst[i] = HnswSpectralF32ToFp16BitsAvx2(src[i]);
}

HNSW_DIST_FILTER_TARGET_AVX2
static void
HnswSpectralMgsOrthonormalizeAvx2(float basis[HNSW_SPECTRAL_RANK][HNSW_DIST_FILTER_MAX_DIM],
								  int r, int dim)
{
	for (int k = 0; k < r; k++)
	{
		float		init_norm2 = HnswSpectralDotF32Avx2(basis[k], basis[k], dim);
		float		norm2;
		float		inv;

		/* Two passes of Modified Gram-Schmidt for machine-precision orthogonality */
		for (int pass = 0; pass < 2; pass++)
		{
			for (int prev = 0; prev < k; prev++)
			{
				float		proj = HnswSpectralDotF32Avx2(basis[k], basis[prev], dim);

				HnswSpectralAxpyF32Avx2(basis[k], -proj, basis[prev], dim);
			}
		}
		norm2 = HnswSpectralDotF32Avx2(basis[k], basis[k], dim);
		if (norm2 <= 1e-12f || (init_norm2 > 0.0f && norm2 <= 1e-10f * init_norm2))
		{
			uint64		s = hnsw_dist_filter_mix64((uint64) k * 0x9e3779b97f4a7c15ULL + 17ULL);

			for (int j = 0; j < dim; j++)
			{
				s = hnsw_dist_filter_mix64(s + (uint64) j);
				basis[k][j] = (s & 1ULL) ? 1.0f : -1.0f;
			}
			for (int pass = 0; pass < 2; pass++)
			{
				for (int prev = 0; prev < k; prev++)
				{
					float		proj = HnswSpectralDotF32Avx2(basis[k], basis[prev], dim);

					HnswSpectralAxpyF32Avx2(basis[k], -proj, basis[prev], dim);
				}
			}
			norm2 = HnswSpectralDotF32Avx2(basis[k], basis[k], dim);
		}
		if (norm2 > 1e-12f)
		{
			inv = 1.0f / sqrtf(norm2);
			for (int j = 0; j < dim; j++)
				basis[k][j] *= inv;
		}
		else
		{
			memset(basis[k], 0, (Size) dim * sizeof(float));
		}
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
HnswSpectralEvalEnergyRangeAvx2(HnswSpectralRelState *rel, int start_idx, int end_idx,
								int dim, int rank,
								const float basis[HNSW_SPECTRAL_RANK][HNSW_DIST_FILTER_MAX_DIM],
								const float *mu, float *e_tot_out)
{
	float		e_tot = 0.0f;
	float		e_top = 0.0f;

	for (int i = start_idx; i < end_idx; i++)
	{
		HnswSpectralCvtFp16ToF32Avx2(rel->reservoir_fp16[i], hnsw_sp_row, dim);
		for (int j = 0; j < dim; j++)
			hnsw_sp_row[j] -= mu[j];
		e_tot += HnswSpectralDotF32Avx2(hnsw_sp_row, hnsw_sp_row, dim);
		for (int k = 0; k < rank; k++)
		{
			float		p = HnswSpectralDotF32Avx2(hnsw_sp_row, basis[k], dim);

			e_top += p * p;
		}
	}
	*e_tot_out = e_tot;
	return (e_tot > 1e-12f) ? (e_top / e_tot) : 0.0f;
}

HNSW_DIST_FILTER_TARGET_AVX2
static float
HnswSpectralEvalEnergyAvx2(HnswSpectralRelState *rel, int ns, int dim, int rank,
						   const float basis[HNSW_SPECTRAL_RANK][HNSW_DIST_FILTER_MAX_DIM],
						   const float *mu, float *e_tot_out)
{
	return HnswSpectralEvalEnergyRangeAvx2(rel, 0, ns, dim, rank, basis, mu, e_tot_out);
}

HNSW_DIST_FILTER_TARGET_AVX2
static void
HnswSpectralRecomputeBasisAvx2(HnswSpectralRelState *rel)
{
	int			ns = (int) rel->res_count;
	int			n_train;
	int			val_start;
	int			val_cnt;
	int			dim = (int) rel->dim;
	int			target_rank = HnswSpectralMaxFitRank(dim, ns);
	float		inv_ns;
	float		norm2_mu = 0.0f;
	double		raw_norm2_sum = 0.0;
	double		centered_norm2_sum = 0.0;
	bool		new_use_mu = false;
	double		var_by_axis[HNSW_SPECTRAL_RANK];
	int			order[HNSW_SPECTRAL_RANK];
	double		val_total_var = 0.0;
	int			d_rot = ((dim + 127) >> 7) << 7;
	double		l1_res_bytes = (double) Max(1, d_rot >> 3);
	double		break_even = (double) HNSW_SPECTRAL_BLOCK_I4_BYTES /
		(l1_res_bytes + (double) HNSW_SPECTRAL_BLOCK_I4_BYTES);
	int			max_blocks;
	int			chosen_blocks = 0;
	bool		chosen_block0_i8 = false;
	double		rem_var = 0.0;
	double		captured_var = 0.0;
	float		eta = 0.0f;
	float		min_energy_ratio = 0.08f;
	uint32		next_idx;
	HnswSpectralEpochData *ep;

	if (ns < 64)
		return;

	/*
	 * 80%/20% held-out train/validation split prevents finite-sample
	 * Marchenko-Pastur eigenvalue inflation when ns <= dim.
	 */
	if (ns >= 128)
	{
		n_train = (ns * 4) / 5;
		val_start = n_train;
		val_cnt = ns - n_train;
	}
	else
	{
		n_train = ns;
		val_start = 0;
		val_cnt = ns;
	}
	inv_ns = 1.0f / (float) ns;

	/* 1. Compute mean and apply non-inflation mean centering gate */
	memset(hnsw_sp_mu, 0, (Size) dim * sizeof(float));
	for (int i = 0; i < ns; i++)
	{
		HnswSpectralCvtFp16ToF32Avx2(rel->reservoir_fp16[i], hnsw_sp_row, dim);
		HnswSpectralAxpyF32Avx2(hnsw_sp_mu, inv_ns, hnsw_sp_row, dim);
		raw_norm2_sum += (double) HnswSpectralDotF32Avx2(hnsw_sp_row, hnsw_sp_row, dim);
	}
	norm2_mu = HnswSpectralDotF32Avx2(hnsw_sp_mu, hnsw_sp_mu, dim);

	for (int i = 0; i < ns; i++)
	{
		HnswSpectralCvtFp16ToF32Avx2(rel->reservoir_fp16[i], hnsw_sp_row, dim);
		for (int j = 0; j < dim; j++)
			hnsw_sp_row[j] -= hnsw_sp_mu[j];
		centered_norm2_sum += (double) HnswSpectralDotF32Avx2(hnsw_sp_row, hnsw_sp_row, dim);
	}

	new_use_mu = (norm2_mu > 1e-12f && centered_norm2_sum < 0.99 * raw_norm2_sum);
	if (!new_use_mu)
	{
		memset(hnsw_sp_mu, 0, (Size) dim * sizeof(float));
		norm2_mu = 0.0f;
	}

	/* 2. Randomized block power iteration on train split (4 iterations) */
	if (target_rank > 0 && raw_norm2_sum > 1e-12)
	{
		for (int k = 0; k < target_rank; k++)
		{
			uint64		s = hnsw_dist_filter_mix64((uint64) (k + 1) * 0xbf58476d1ce4e5b9ULL ^ (uint64) dim);

			for (int j = 0; j < dim; j++)
			{
				s = hnsw_dist_filter_mix64(s + (uint64) j);
				hnsw_sp_Q[k][j] = (s & 1ULL) ? 1.0f : -1.0f;
			}
		}
		HnswSpectralMgsOrthonormalizeAvx2(hnsw_sp_Q, target_rank, dim);

		for (int iter = 0; iter < 4; iter++)
		{
			for (int k = 0; k < target_rank; k++)
				memset(hnsw_sp_Y[k], 0, (Size) dim * sizeof(float));

			for (int i = 0; i < n_train; i++)
			{
				HnswSpectralCvtFp16ToF32Avx2(rel->reservoir_fp16[i], hnsw_sp_row, dim);
				if (new_use_mu)
					for (int j = 0; j < dim; j++)
						hnsw_sp_row[j] -= hnsw_sp_mu[j];

				for (int k = 0; k < target_rank; k++)
				{
					float		proj = HnswSpectralDotF32Avx2(hnsw_sp_row, hnsw_sp_Q[k], dim);

					if (proj != 0.0f)
						HnswSpectralAxpyF32Avx2(hnsw_sp_Y[k], proj, hnsw_sp_row, dim);
				}
			}
			for (int k = 0; k < target_rank; k++)
				memcpy(hnsw_sp_Q[k], hnsw_sp_Y[k], (Size) dim * sizeof(float));
			HnswSpectralMgsOrthonormalizeAvx2(hnsw_sp_Q, target_rank, dim);
		}

		/* 3. Measure unbiased held-out variance per axis and sort descending */
		for (int k = 0; k < target_rank; k++)
		{
			var_by_axis[k] = 0.0;
			order[k] = k;
		}
		for (int i = val_start; i < ns; i++)
		{
			HnswSpectralCvtFp16ToF32Avx2(rel->reservoir_fp16[i], hnsw_sp_row, dim);
			if (new_use_mu)
				for (int j = 0; j < dim; j++)
					hnsw_sp_row[j] -= hnsw_sp_mu[j];
			val_total_var += (double) HnswSpectralDotF32Avx2(hnsw_sp_row, hnsw_sp_row, dim);
			for (int k = 0; k < target_rank; k++)
			{
				double		c = (double) HnswSpectralDotF32Avx2(hnsw_sp_row, hnsw_sp_Q[k], dim);

				var_by_axis[k] += c * c;
			}
		}

		/* Insertion sort descending by held-out variance (target_rank <= 160) */
		for (int i = 1; i < target_rank; i++)
		{
			int			key = order[i];
			double		kv = var_by_axis[key];
			int			j = i - 1;

			while (j >= 0 && var_by_axis[order[j]] < kv)
			{
				order[j + 1] = order[j];
				j--;
			}
			order[j + 1] = key;
		}

		/*
		 * 4. Runtime eigenvalue reverse water-filling on held-out variance:
		 * keep each 32-dim 4-bit block (18 B) only while its fractional reduction
		 * of remaining variance beats spending 18 B on 1-bit residual.
		 */
		max_blocks = target_rank / HNSW_SPECTRAL_BLOCK_DIMS;
		rem_var = val_total_var;
		captured_var = 0.0;
		for (int b = 0; b < max_blocks; b++)
		{
			double		blk_var = 0.0;

			for (int j = 0; j < HNSW_SPECTRAL_BLOCK_DIMS; j++)
				blk_var += var_by_axis[order[b * HNSW_SPECTRAL_BLOCK_DIMS + j]];

			if (rem_var > 1e-12 && (blk_var / rem_var) > break_even)
			{
				chosen_blocks = b + 1;
				captured_var += blk_var;
				rem_var -= blk_var;
				if (rem_var < 0.0)
					rem_var = 0.0;
			}
			else
				break;
		}
		if (val_total_var > 1e-12)
		{
			double		ratio = captured_var / val_total_var;

			if (ratio < 0.0)
				ratio = 0.0;
			else if (ratio > 1.0)
				ratio = 1.0;
			eta = (float) ratio;
		}
		if (eta < min_energy_ratio)
			chosen_blocks = 0;

		/*
		 * 5. Exact held-out block-0 4-bit vs 8-bit quantization noise test:
		 * upgrade block 0 to signed i8 (34 B) iff 4-bit IP noise variance > L1 residual IP variance.
		 */
		if (chosen_blocks > 0)
		{
			double		n_val = (double) Max(1, val_cnt);
			double		blk0_err_var[HNSW_SPECTRAL_BLOCK_DIMS] = {0};
			float		blk0_c[HNSW_SPECTRAL_BLOCK_DIMS];
			double		top_4b_ip_var = 0.0;
			double		mean_rem_norm2 = rem_var / n_val;
			const double sig_l1 = 0.7555;
			double		res_l1_ip_var = (sig_l1 * sig_l1 / (double) d_rot) * mean_rem_norm2 * mean_rem_norm2;

			for (int i = val_start; i < ns; i++)
			{
				float		max_abs = 0.0f;

				HnswSpectralCvtFp16ToF32Avx2(rel->reservoir_fp16[i], hnsw_sp_row, dim);
				if (new_use_mu)
					for (int j = 0; j < dim; j++)
						hnsw_sp_row[j] -= hnsw_sp_mu[j];
				for (int j = 0; j < HNSW_SPECTRAL_BLOCK_DIMS; j++)
				{
					float		c = HnswSpectralDotF32Avx2(hnsw_sp_row, hnsw_sp_Q[order[j]], dim);
					float		ac = fabsf(c);

					blk0_c[j] = c;
					if (ac > max_abs)
						max_abs = ac;
				}
				if (max_abs > 1e-12f)
				{
					float		scale_q = HnswSpectralFp16BitsToF32Avx2(
						HnswSpectralF32ToFp16BitsAvx2(max_abs / 7.5f));

					if (scale_q > 0.0f && isfinite(scale_q))
					{
						float		inv = 1.0f / scale_q;

						for (int j = 0; j < HNSW_SPECTRAL_BLOCK_DIMS; j++)
						{
							float		q4 = floorf(blk0_c[j] * inv + 8.0f);
							double		err;

							if (q4 < 0.0f)
								q4 = 0.0f;
							else if (q4 > 15.0f)
								q4 = 15.0f;
							err = (double) ((q4 - 7.5f) * scale_q - blk0_c[j]);
							blk0_err_var[j] += err * err;
						}
					}
				}
			}

			for (int j = 0; j < HNSW_SPECTRAL_BLOCK_DIMS; j++)
				top_4b_ip_var += (var_by_axis[order[j]] / n_val) * (blk0_err_var[j] / n_val);
			chosen_block0_i8 = (top_4b_ip_var > res_l1_ip_var);

			/* 6. Copy sorted top chosen_r rows and run 2-pass refinement on 100% of samples */
			{
				int			chosen_r = chosen_blocks * HNSW_SPECTRAL_BLOCK_DIMS;

				for (int new_k = 0; new_k < chosen_r; new_k++)
					memcpy(hnsw_sp_Y[new_k], hnsw_sp_Q[order[new_k]], (Size) dim * sizeof(float));
				for (int new_k = 0; new_k < chosen_r; new_k++)
					memcpy(hnsw_sp_Q[new_k], hnsw_sp_Y[new_k], (Size) dim * sizeof(float));

				if (n_train < ns)
				{
					for (int iter = 0; iter < 2; iter++)
					{
						for (int k = 0; k < chosen_r; k++)
							memset(hnsw_sp_Y[k], 0, (Size) dim * sizeof(float));
						for (int i = 0; i < ns; i++)
						{
							HnswSpectralCvtFp16ToF32Avx2(rel->reservoir_fp16[i], hnsw_sp_row, dim);
							if (new_use_mu)
								for (int j = 0; j < dim; j++)
									hnsw_sp_row[j] -= hnsw_sp_mu[j];
							for (int k = 0; k < chosen_r; k++)
							{
								float		proj = HnswSpectralDotF32Avx2(hnsw_sp_row, hnsw_sp_Q[k], dim);

								if (proj != 0.0f)
									HnswSpectralAxpyF32Avx2(hnsw_sp_Y[k], proj, hnsw_sp_row, dim);
							}
						}
						for (int k = 0; k < chosen_r; k++)
							memcpy(hnsw_sp_Q[k], hnsw_sp_Y[k], (Size) dim * sizeof(float));
						HnswSpectralMgsOrthonormalizeAvx2(hnsw_sp_Q, chosen_r, dim);
					}
				}
				else
				{
					HnswSpectralMgsOrthonormalizeAvx2(hnsw_sp_Q, chosen_r, dim);
				}
			}
		}
	}

	{
		bool		new_r_active = (chosen_blocks > 0);

		/*
		 * Avoid retiring valid epochs when an isotropic/high-rank relation stays
		 * in r_active == false mode with a stable mean vector.
		 */
		if (rel->curr_epoch >= 3U && rel->epochs[rel->active_epoch_idx].valid)
		{
			const HnswSpectralEpochData *cur = &rel->epochs[rel->active_epoch_idx];

			if (!cur->r_active && !new_r_active && cur->use_mu == new_use_mu)
			{
				float		diff2 = 0.0f;

				if (new_use_mu)
				{
					HnswSpectralCvtFp16ToF32Avx2(cur->mu_fp16, hnsw_sp_row, dim);
					for (int j = 0; j < dim; j++)
					{
						float		d = hnsw_sp_mu[j] - hnsw_sp_row[j];

						diff2 += d * d;
					}
				}
				if (diff2 <= 0.15f * Max(cur->norm2_mu, (float) (val_total_var / (double) Max(1, val_cnt)) + 1e-6f))
					return;
			}
		}

		next_idx = rel->curr_epoch % HNSW_SPECTRAL_MAX_EPOCHS;
		ep = &rel->epochs[next_idx];
		ep->valid = false;
		pg_write_barrier();

		ep->epoch_id = rel->curr_epoch + 1U;
		ep->r_active = new_r_active;
		ep->use_mu = new_use_mu;
		ep->num_pca_blocks = (uint8) chosen_blocks;
		ep->block0_i8 = chosen_block0_i8;
		ep->norm2_mu = norm2_mu;
		ep->eta_captured = eta;
	}
	HnswSpectralCvtF32ToFp16Avx2(hnsw_sp_mu, ep->mu_fp16, dim);
	if (ep->r_active)
	{
		int			chosen_r = (int) ep->num_pca_blocks * HNSW_SPECTRAL_BLOCK_DIMS;

		for (int k = 0; k < chosen_r; k++)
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
								   const float *basis, int stride,
								   int dim, int rank, float *top_out, float *res_out)
{
	if (res_out != NULL)
		memcpy(res_out, x_in, (Size) dim * sizeof(float));

	/*
	 * Fused 8-row tile: dot x_in with u[k..k+7] and immediately subtract
	 * top[k..k+7] * u[k..k+7] from res_out while all 8 rows (~25 KB) stay
	 * L1D-resident (halves U_r memory traffic and eliminates L1D set conflicts).
	 */
	for (int k = 0; k < rank; k += 8)
	{
		const float *u0 = basis + (Size) (k + 0) * stride;
		const float *u1 = basis + (Size) (k + 1) * stride;
		const float *u2 = basis + (Size) (k + 2) * stride;
		const float *u3 = basis + (Size) (k + 3) * stride;
		const float *u4 = basis + (Size) (k + 4) * stride;
		const float *u5 = basis + (Size) (k + 5) * stride;
		const float *u6 = basis + (Size) (k + 6) * stride;
		const float *u7 = basis + (Size) (k + 7) * stride;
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

		if (res_out != NULL)
		{
			__m256		v0 = _mm256_set1_ps(s[0]);
			__m256		v1 = _mm256_set1_ps(s[1]);
			__m256		v2 = _mm256_set1_ps(s[2]);
			__m256		v3 = _mm256_set1_ps(s[3]);
			__m256		v4 = _mm256_set1_ps(s[4]);
			__m256		v5 = _mm256_set1_ps(s[5]);
			__m256		v6 = _mm256_set1_ps(s[6]);
			__m256		v7 = _mm256_set1_ps(s[7]);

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
				res_out[i] -= s[0] * u0[i] + s[1] * u1[i] +
					s[2] * u2[i] + s[3] * u3[i] +
					s[4] * u4[i] + s[5] * u5[i] +
					s[6] * u6[i] + s[7] * u7[i];
		}
	}
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline uint32
HnswSpectralPackTopBlocksAvx2(const float *x_top, uint8 num_pca_blocks,
							  bool block0_i8, uint8 *dst)
{
	uint32		blk_off = 0U;

	for (uint8 b = 0; b < num_pca_blocks; b++)
	{
		const float *blk_c = x_top + (int) b * HNSW_SPECTRAL_BLOCK_DIMS;
		float		max_abs = 0.0f;

		for (int j = 0; j < HNSW_SPECTRAL_BLOCK_DIMS; j++)
		{
			float		av = fabsf(blk_c[j]);

			if (av > max_abs)
				max_abs = av;
		}

		if (b == 0 && block0_i8)
		{
			if (max_abs > 1e-12f)
			{
				uint16		sc_h = HnswSpectralF32ToFp16BitsAvx2(max_abs / 127.0f);
				float		scale_q = HnswSpectralFp16BitsToF32Avx2(sc_h);

				if (scale_q > 0.0f && isfinite(scale_q))
				{
					float		inv = 1.0f / scale_q;

					memcpy(dst + blk_off, &sc_h, sizeof(uint16));
					for (int j = 0; j < HNSW_SPECTRAL_BLOCK_DIMS; j++)
					{
						int32		q8 = (int32) lrintf(blk_c[j] * inv);

						if (q8 < -127)
							q8 = -127;
						else if (q8 > 127)
							q8 = 127;
						dst[blk_off + 2U + j] = (uint8) (int8) q8;
					}
					blk_off += HNSW_SPECTRAL_BLOCK_I8_BYTES;
					continue;
				}
			}
			memset(dst + blk_off, 0, HNSW_SPECTRAL_BLOCK_I8_BYTES);
			blk_off += HNSW_SPECTRAL_BLOCK_I8_BYTES;
		}
		else
		{
			if (max_abs > 1e-12f)
			{
				uint16		sc_h = HnswSpectralF32ToFp16BitsAvx2(max_abs / 7.5f);
				float		scale_q = HnswSpectralFp16BitsToF32Avx2(sc_h);

				if (scale_q > 0.0f && isfinite(scale_q))
				{
					float		inv = 1.0f / scale_q;

					memcpy(dst + blk_off, &sc_h, sizeof(uint16));
					for (int j = 0; j < 16; j++)
					{
						float		flo = floorf(blk_c[j] * inv + 8.0f);
						float		fhi = floorf(blk_c[16 + j] * inv + 8.0f);

						if (flo < 0.0f)
							flo = 0.0f;
						else if (flo > 15.0f)
							flo = 15.0f;
						if (fhi < 0.0f)
							fhi = 0.0f;
						else if (fhi > 15.0f)
							fhi = 15.0f;
						dst[blk_off + 2U + j] = (uint8) (((uint8) flo & 0x0FU) | ((uint8) fhi << 4));
					}
					blk_off += HNSW_SPECTRAL_BLOCK_I4_BYTES;
					continue;
				}
			}
			memset(dst + blk_off, 0, HNSW_SPECTRAL_BLOCK_I4_BYTES);
			blk_off += HNSW_SPECTRAL_BLOCK_I4_BYTES;
		}
	}
	return blk_off;
}

static inline uint8
HnswSpectralDfBlocks(uint8 num_pca_blocks, bool block0_i8, int res_bytes)
{
	uint8		b = 1;
	int			base_lines;

	if (num_pca_blocks == 0)
		return 0;
	base_lines = (64 + (int) HnswSpectralTopBytes(1, block0_i8) + res_bytes + 63) >> 6;
	while (b < num_pca_blocks)
	{
		int			next_lines = (64 + (int) HnswSpectralTopBytes((uint8) (b + 1), block0_i8) + res_bytes + 63) >> 6;

		if (next_lines > base_lines)
			break;
		b++;
	}
	return b;
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline float
HnswSpectralDotF32I4Block32Avx2(const float *q32, const uint8 *nibbles16)
{
	__m128i		raw = _mm_loadu_si128((const __m128i *) nibbles16);
	__m128i		mask = _mm_set1_epi8(0x0f);
	__m128i		lo16 = _mm_and_si128(raw, mask);
	__m128i		hi16 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
	__m128i		lo16_hi = _mm_srli_si128(lo16, 8);
	__m128i		hi16_hi = _mm_srli_si128(hi16, 8);
	__m256		acc0 = _mm256_mul_ps(_mm256_loadu_ps(q32 + 0),
									 _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo16)));
	__m256		acc1 = _mm256_mul_ps(_mm256_loadu_ps(q32 + 8),
									 _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo16_hi)));
	__m128		s128;
	__m128		shuf;

	acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q32 + 16),
						   _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi16)), acc0);
	acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q32 + 24),
						   _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi16_hi)), acc1);
	acc0 = _mm256_add_ps(acc0, acc1);
	s128 = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
	shuf = _mm_movehdup_ps(s128);
	s128 = _mm_add_ps(s128, shuf);
	shuf = _mm_movehl_ps(shuf, s128);
	return _mm_cvtss_f32(_mm_add_ss(s128, shuf));
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline float
HnswSpectralDotF32I8Block32Avx2(const float *q32, const int8 *xi32)
{
	__m256		acc0 = _mm256_mul_ps(_mm256_loadu_ps(q32 + 0),
									 _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (xi32 + 0)))));
	__m256		acc1 = _mm256_mul_ps(_mm256_loadu_ps(q32 + 8),
									 _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (xi32 + 8)))));
	__m128		s128;
	__m128		shuf;

	acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q32 + 16),
						   _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (xi32 + 16)))),
						   acc0);
	acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q32 + 24),
						   _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (xi32 + 24)))),
						   acc1);
	acc0 = _mm256_add_ps(acc0, acc1);
	s128 = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
	shuf = _mm_movehdup_ps(s128);
	s128 = _mm_add_ps(s128, shuf);
	shuf = _mm_movehl_ps(shuf, s128);
	return _mm_cvtss_f32(_mm_add_ss(s128, shuf));
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline float
HnswSpectralEvalTopBlocksAvx2(const HnswSpectralQueryEpoch *qp,
							  const uint8 *top_ptr,
							  uint8 num_blocks,
							  bool block0_i8,
							  float *var_dot_top_out)
{
	float		dot_top = 0.0f;
	float		var_top = 0.0f;
	uint32		blk_off = 0U;

	for (uint8 b = 0; b < num_blocks; b++)
	{
		uint16		sc_bits;

		memcpy(&sc_bits, top_ptr + blk_off, sizeof(uint16));
		if (b == 0 && block0_i8)
		{
			if (sc_bits != 0)
			{
				float		scale = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) sc_bits)));
				float		raw = HnswSpectralDotF32I8Block32Avx2(qp->q_top_f32,
																  (const int8 *) (top_ptr + blk_off + 2U));

				dot_top += scale * raw;
				var_top += qp->q_top_blk_norm2[0] * scale * scale * (1.0f / 12.0f);
			}
			blk_off += HNSW_SPECTRAL_BLOCK_I8_BYTES;
		}
		else
		{
			if (sc_bits != 0)
			{
				float		scale = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) sc_bits)));
				float		raw = HnswSpectralDotF32I4Block32Avx2(qp->q_top_f32 + (int) b * HNSW_SPECTRAL_BLOCK_DIMS,
																  top_ptr + blk_off + 2U);

				dot_top += scale * (raw - 7.5f * qp->sum_q_top_blocks[b]);
				var_top += qp->q_top_blk_norm2[b] * scale * scale * (1.0f / 12.0f);
			}
			blk_off += HNSW_SPECTRAL_BLOCK_I4_BYTES;
		}
	}
	*var_dot_top_out = var_top;
	return dot_top;
}

HNSW_DIST_FILTER_TARGET_AVX2
static inline uint32
HnswSpectralEnsureLocalCacheAvx2(Oid dbOid, RelFileNumber relNode, int dim,
								 const HnswSpectralEpochData *ep)
{
	uint32		slot = ep->epoch_id % HNSW_SPECTRAL_MAX_EPOCHS;
	int			rank = (int) ep->num_pca_blocks * HNSW_SPECTRAL_BLOCK_DIMS;
	int			stride = ((dim + 7) & ~7) + 8;

	if (likely(hnsw_sp_cache_db[slot] == dbOid && hnsw_sp_cache_rel[slot] == relNode &&
			   hnsw_sp_cache_epoch[slot] == ep->epoch_id &&
			   hnsw_sp_cache_stride[slot] == stride))
		return slot;
	if (ep->use_mu)
		HnswSpectralCvtFp16ToF32Avx2(ep->mu_fp16, hnsw_sp_cache_mu[slot], dim);
	if (ep->r_active && rank > 0)
	{
		for (int k = 0; k < rank; k++)
			HnswSpectralCvtFp16ToF32Avx2(ep->U_r_fp16[k],
										 hnsw_sp_cache_Ur[slot] + (Size) k * stride,
										 dim);
	}
	hnsw_sp_cache_db[slot] = dbOid;
	hnsw_sp_cache_rel[slot] = relNode;
	hnsw_sp_cache_epoch[slot] = ep->epoch_id;
	hnsw_sp_cache_stride[slot] = stride;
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

	/* 3-stage warmup (256, 512, 2048) then periodic drift/activation check */
	{
		uint64		check_interval = (rel->curr_epoch >= 3U &&
									  rel->epochs[rel->active_epoch_idx].valid &&
									  !rel->epochs[rel->active_epoch_idx].r_active)
			? 131072ULL : 32768ULL;

		if ((rel->curr_epoch == 0 && rel->res_count >= 256) ||
			(rel->curr_epoch == 1 && rel->res_count >= 512) ||
			(rel->curr_epoch == 2 && seen >= 2048ULL) ||
			(seen - (uint64) rel->last_recompute_seen >= check_interval))
		{
			bool		need_recompute = (rel->curr_epoch < 3);

			if (!need_recompute && rel->epochs[rel->active_epoch_idx].valid)
			{
				const HnswSpectralEpochData *cur = &rel->epochs[rel->active_epoch_idx];
				int			rank = (int) cur->num_pca_blocks * HNSW_SPECTRAL_BLOCK_DIMS;
				float		e_tot = 0.0f;
				float		tau = 0.08f;

				if (cur->r_active && rank > 0)
				{
					float		eta_now;

					HnswSpectralCvtFp16ToF32Avx2(cur->mu_fp16, hnsw_sp_mu, (int) dim);
					for (int k = 0; k < rank; k++)
						HnswSpectralCvtFp16ToF32Avx2(cur->U_r_fp16[k], hnsw_sp_Q[k], (int) dim);
					eta_now = HnswSpectralEvalEnergyAvx2(rel, (int) rel->res_count, (int) dim,
														 rank, hnsw_sp_Q, hnsw_sp_mu, &e_tot);
					if (eta_now < tau * 0.70f || eta_now < cur->eta_captured * 0.65f)
						need_recompute = true;
				}
				else
				{
					need_recompute = true;
				}
			}

			rel->last_recompute_seen = (uint32) seen;
			if (need_recompute)
				HnswSpectralRecomputeBasisAvx2(rel);
		}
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

/*
 * Pack MorphCache 1-bit residual plane to exact target_bytes (zero tail padding).
 * For full 32B chunks, packs 8x32 bit-interleaved slices via AVX2.
 * For a final partial chunk of rem_bytes (1..31):
 *   - If this chunk reaches padded and (padded - base) == rem_bytes * 8 (e.g. 784d
 *     L1 = 112B where chunk 3 has 128 coords in 16 bytes), packs those coords densely
 *     into bytes 0..rem_bytes-1 across slices 0..7.
 *   - Otherwise (sub-bit prefix inside a full 256-coord chunk, e.g. Q50=56B or Q25=28B),
 *     packs bytes 0..rem_bytes-1 across slices 0..7 from x_rot[base + sl*32 + byte_i],
 *     producing bit-for-bit identical bytes to truncating a full L1 plane!
 */
HNSW_DIST_FILTER_TARGET_AVX2
static inline void
HnswSpectralPack1BitBytesAvx2(const float *x_rot, int padded, int target_bytes,
							  uint8 *out_bits, float *raw_ip_out)
{
	const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
	const __m256 vzero = _mm256_setzero_ps();
	__m256		vip = _mm256_setzero_ps();
	float		tmpf[8];
	float		raw_ip = 0.0f;
	int			full_chunks = target_bytes >> 5;
	int			rem_bytes = target_bytes & 31;

	for (int c = 0; c < full_chunks; c++)
	{
		int			base = c << 8;
		uint8	   *dst = out_bits + (c << 5);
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

	if (rem_bytes > 0)
	{
		int			base = full_chunks << 8;
		int			rem_padded = padded - base;
		int			stride = (rem_padded < 256 && rem_padded == (rem_bytes << 3)) ? rem_bytes : 32;
		uint8	   *dst = out_bits + (full_chunks << 5);

		memset(dst, 0, (Size) rem_bytes);
		for (int sl = 0; sl < 8; sl++)
		{
			const float *p = x_rot + base + sl * stride;

			for (int byte_i = 0; byte_i < rem_bytes; byte_i++)
			{
				float		v = p[byte_i];

				raw_ip += fabsf(v);
				if (v >= 0.0f)
					dst[byte_i] |= (uint8) (1U << sl);
			}
		}
	}

	_mm256_storeu_ps(tmpf, vip);
	for (int k = 0; k < 8; k++)
		raw_ip += tmpf[k];

	*raw_ip_out = raw_ip;
}

/*
 * Pack MorphCache 2nd-bit (L2) plane to exact l1_bytes = padded / 8 (zero tail padding).
 * Matches HnswSpectralPack1BitBytesAvx2's dense final-chunk layout for non-256-multiple dims.
 */
HNSW_DIST_FILTER_TARGET_AVX2
static inline void
HnswSpectralPackMorphCacheL2BytesAvx2(const float *x_rot, int padded, int target_bytes,
								float delta, uint8 *out_bits,
								float *raw_ip_out, float *norm2_out)
{
	const float center = 1.5f;
	const int	bit_shift = 2;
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
	int			full_chunks = target_bytes >> 5;
	int			rem_bytes = target_bytes & 31;

	for (int c = 0; c < full_chunks; c++)
	{
		int			base = c << 8;
		uint8	   *dst = out_bits + (c << 5);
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

	if (rem_bytes > 0)
	{
		int			base = full_chunks << 8;
		int			rem_padded = padded - base;
		int			stride = (rem_padded < 256 && rem_padded == (rem_bytes << 3)) ? rem_bytes : 32;
		uint8	   *dst = out_bits + (full_chunks << 5);

		memset(dst, 0, (Size) rem_bytes);
		for (int sl = 0; sl < 8; sl++)
		{
			const float *p = x_rot + base + sl * stride;

			for (int byte_i = 0; byte_i < rem_bytes; byte_i++)
			{
				float		v = p[byte_i];
				float		sc = fabsf(v) * inv_delta;
				int			bin_pos = (sc >= 7.0f) ? 7 : (int) sc;
				int			u4 = (v >= 0.0f) ? (8 + bin_pos) : (7 - bin_pos);
				int			prefix = u4 >> bit_shift;
				float		qh = (float) prefix - center;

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

/*
 * Finalize MorphCache query residual quantization:
 *  - Repacks final partial chunk (when padded % 256 != 0, e.g. 784d -> 896) densely
 *    into bytes 0..rem_bytes-1 across slices 0..7 so L1/L2 need zero tail padding.
 *  - Precomputes exact C_q_tier[0..3] sums for Q25, Q50, L1, L2.
 */
static inline void
HnswSpectralFinalizeRingQueryI8(int dim, int padded, HnswSpectralQueryEpoch *qp)
{
	if ((padded & 255) != 0)
	{
		int			base = padded & ~255;
		int			rem_coords = padded - base;
		int			rem_bytes = rem_coords >> 3;
		int8		tail_copy[256];

		memcpy(tail_copy, qp->q_res_i8 + base, (Size) rem_coords);
		memset(qp->q_res_i8 + base, 0, 256);
		for (int sl = 0; sl < 8; sl++)
		{
			for (int byte_i = 0; byte_i < rem_bytes; byte_i++)
				qp->q_res_i8[base + (sl << 5) + byte_i] = tail_copy[sl * rem_bytes + byte_i];
		}
	}

	qp->C_q_tier[HNSW_MORPHCACHE_TIER_L1] = qp->C_q;
	qp->C_q_tier[HNSW_MORPHCACHE_TIER_L2] = qp->C_q;

	/* Progressive chunk-aligned ~0.5-bit early-exit prefix for L1/L2 hits */
	{
		int			l1_bytes = padded >> 3;
		int			full_chunks = l1_bytes >> 5;

		if (full_chunks >= 2)
		{
			int			prog_chunks = (full_chunks + 1) >> 1;
			int			prog_coords = prog_chunks << 8;
			int32		cq_prog = 0;

			for (int i = 0; i < prog_coords; i++)
				cq_prog += (int32) qp->q_res_i8[i];
			qp->prog_chunks1 = (uint16) prog_chunks;
			qp->prog_scale_mult = (float) padded / (float) prog_coords;
			qp->C_q_prog = cq_prog;
		}
		else
		{
			qp->prog_chunks1 = 0;
			qp->prog_scale_mult = 1.0f;
			qp->C_q_prog = qp->C_q;
		}
	}

	for (uint8 t = HNSW_MORPHCACHE_TIER_Q25; t <= HNSW_MORPHCACHE_TIER_Q50; t++)
	{
		int			tb = (int) HnswMorphCacheTierResBytes(dim, t);
		int			fc = tb >> 5;
		int			rb = tb & 31;
		int32		cq = 0;

		if (tb == (padded >> 3))
		{
			qp->C_q_tier[t] = qp->C_q;
			continue;
		}
		for (int i = 0; i < (fc << 8); i++)
			cq += (int32) qp->q_res_i8[i];
		if (rb > 0)
		{
			int			base = fc << 8;

			for (int sl = 0; sl < 8; sl++)
			{
				const int8 *p = qp->q_res_i8 + base + (sl << 5);

				for (int byte_i = 0; byte_i < rb; byte_i++)
					cq += (int32) p[byte_i];
			}
		}
		qp->C_q_tier[t] = cq;
	}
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
		qp->num_pca_blocks = 0;
		qp->block0_i8 = false;
		qp->q_uses_mu = false;
		qp->q_dot_mu = 0.0f;
		qp->norm2_mu = 0.0f;
		qp->q_top_ks2_norm2 = 0.0f;
		qp->q_top_head_norm2 = 0.0f;
		qp->q_top_tail_norm2 = 0.0f;
		memset(qp->sum_q_top_blocks, 0, sizeof(qp->sum_q_top_blocks));
		memset(qp->q_top_blk_norm2, 0, sizeof(qp->q_top_blk_norm2));
		qp->q_res_norm2 = sq->norm2_q;
		qp->q_res_ks2_norm2 = sq->ks2 * sq->norm2_q;
		HnswDistFilterRotateVecAvx2(dim, sq->q_raw, q_rot, nchunks);
		if (!HnswDistFilterQuantizeI8Avx2(q_rot, padded, nchunks1 * 256,
										  qp->q_res_i8, &qp->q_scale_res, &qp->C_q))
			return false;
		if (sq->is_ring)
			HnswSpectralFinalizeRingQueryI8(dim, padded, qp);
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
	qp->num_pca_blocks = ep->r_active
		? (sq->is_ring ? ep->num_pca_blocks
					   : HnswSpectralDfBlocks(ep->num_pca_blocks, ep->block0_i8, (int) sq->res_bytes))
		: 0;
	qp->block0_i8 = (qp->num_pca_blocks > 0) ? ep->block0_i8 : false;
	qp->norm2_mu = ep->norm2_mu;
	memset(qp->sum_q_top_blocks, 0, sizeof(qp->sum_q_top_blocks));
	memset(qp->q_top_blk_norm2, 0, sizeof(qp->q_top_blk_norm2));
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

		if (qp->r_active && qp->num_pca_blocks > 0)
		{
			int			nb = (int) qp->num_pca_blocks;
			int			rank = nb * HNSW_SPECTRAL_BLOCK_DIMS;
			float		q_top_norm2 = 0.0f;

			HnswSpectralProjectAndSubtractAvx2(q_work, hnsw_sp_cache_Ur[cslot],
											   hnsw_sp_cache_stride[cslot],
											   dim, rank, q_top, q_res);
			for (int b = 0; b < nb; b++)
			{
				float		bsum = 0.0f;
				float		bn2 = 0.0f;

				for (int j = 0; j < HNSW_SPECTRAL_BLOCK_DIMS; j++)
				{
					int			k = b * HNSW_SPECTRAL_BLOCK_DIMS + j;
					float		v = q_top[k];

					qp->q_top_f32[k] = v;
					bsum += v;
					bn2 += v * v;
				}
				qp->sum_q_top_blocks[b] = bsum;
				qp->q_top_blk_norm2[b] = bn2;
				q_top_norm2 += bn2;
			}
			qp->q_top_ks2_norm2 = sq->ks2 * q_top_norm2;
			qp->q_top_head_norm2 = qp->q_top_blk_norm2[0];
			qp->q_top_tail_norm2 = q_top_norm2 - qp->q_top_blk_norm2[0];
		}
		else
		{
			memcpy(q_res, q_work, (Size) dim * sizeof(float));
			qp->q_top_ks2_norm2 = 0.0f;
			qp->q_top_head_norm2 = 0.0f;
			qp->q_top_tail_norm2 = 0.0f;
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
	if (sq->is_ring)
		HnswSpectralFinalizeRingQueryI8(dim, padded, qp);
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
	int			top_bytes = 0;
	int			nchunks = (dim + 127) >> 7;
	int			padded = nchunks << 7;
	int			nchunks1 = (nchunks + 1) >> 1;
	int			res_bytes = nchunks1 * 32;
	HnswSpectralRelState *rel;
	const HnswSpectralEpochData *ep = NULL;
	int			max_payload;
	uint8		slot_lines;

	rel = HnswSpectralGetRelState(sq->dbOid, sq->relNode, sq->dim, true);
	if (rel != NULL && rel->curr_epoch > 0)
	{
		uint32		idx = rel->active_epoch_idx;

		if (idx < HNSW_SPECTRAL_MAX_EPOCHS && rel->epochs[idx].valid)
		{
			ep = &rel->epochs[idx];
			if (ep->r_active && ep->num_pca_blocks > 0)
			{
				uint8		df_blks = HnswSpectralDfBlocks(ep->num_pca_blocks, ep->block0_i8, res_bytes);

				top_bytes = (int) HnswSpectralTopBytes(df_blks, ep->block0_i8);
			}
		}
	}

	max_payload = top_bytes + res_bytes;
	slot_lines = (uint8) ((64 + max_payload + 63) >> 6);

	memcpy(sq->q_raw, q_src, (Size) dim * sizeof(float));
	sq->nchunks = (uint16) nchunks;
	sq->nchunks1 = (uint16) nchunks1;
	sq->b1_lines = (uint8) ((res_bytes + 63) >> 6);
	sq->sub_dim = (uint16) padded;
	sq->res_nchunks1 = (uint16) nchunks1;
	sq->res_bytes = (uint16) res_bytes;
	sq->sp_max_tiers = (uint8) Min(HNSW_MORPHCACHE_MAX_TIERS_LIMIT, Max(1, hnsw_morphcache_max_tiers));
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
	int			dim = (int) sq->dim;
	uint8		df_blocks = 0;
	bool		block0_i8 = false;
	int			rank = 0;
	int			nchunks = (int) sq->nchunks;
	int			padded = nchunks << 7;
	bool		is_secondary = (tier > 0);
	bool		r_active = false;
	bool		uses_mu = false;
	float		dot_x_mu = 0.0f;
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
		df_blocks = ep->r_active
			? HnswSpectralDfBlocks(ep->num_pca_blocks, ep->block0_i8, (int) sq->res_bytes)
			: 0;
		block0_i8 = (df_blocks > 0) ? ep->block0_i8 : false;
		rank = (int) df_blocks * HNSW_SPECTRAL_BLOCK_DIMS;
		r_active = (df_blocks > 0) &&
			((int) HnswSpectralTopBytes(df_blocks, block0_i8) + (int) sq->res_bytes <= avail_payload);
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
		float		sub_e = 0.0f;

		HnswSpectralProjectAndSubtractAvx2(x_work, hnsw_sp_cache_Ur[cslot],
										   hnsw_sp_cache_stride[cslot],
										   dim, rank, x_top, x_res);
		if (!is_secondary)
		{
			uint32		top_b = HnswSpectralPackTopBlocksAvx2(x_top, df_blocks, block0_i8, slot->payload);

			res_dst = slot->payload + top_b;
		}
		else
			res_dst = slot->payload;
		for (int k = 0; k < rank; k++)
			sub_e += x_top[k] * x_top[k];
		norm2_res = norm2_work - sub_e;
		if (unlikely(norm2_res <= 1e-20f))
			norm2_res = HnswSpectralDotF32Avx2(x_res, x_res, dim);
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
		hdr->sp.mode_tag = (uint8) HNSW_DF_MODE_MORPHCACHE;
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
		hdr->sp.scale_top = 0.0f;
		hdr->sp.dot_x_mu = dot_x_mu;
		hdr->sp.norm2_res = norm2_res;
		hdr->sp.basis_epoch = (uint16) ep_id;
		hdr->sp.flags = (uint8) ((r_active ? HNSW_SPECTRAL_FLAG_R_ACTIVE : 0U) |
								 (uses_mu ? HNSW_SPECTRAL_FLAG_USES_MU : 0U) |
								 (r_active ? (((uint32) df_blocks & 7U) << 2) : 0U) |
								 ((r_active && block0_i8) ? (1U << 5) : 0U));
		hdr->sp.mode_tag = (uint8) HNSW_DF_MODE_MORPHCACHE;
		return true;
	}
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
	float		dot_x_mu;
	float		norm2_res;
	uint16		basis_epoch;
	uint8		flags;
	const HnswSpectralQueryEpoch *qp = NULL;
	int32		dot_b1;
	int			nchunks1;
	int			half_chunks1;
	int			padded = (int) sq->nchunks << 7;
	const uint8 *res_ptr;
	float		res_est;
	float		top_est = 0.0f;
	float		sigma2_top = 0.0f;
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
				 hdr->dim != sq->dim || hdr->sp.mode_tag != (uint8) HNSW_DF_MODE_MORPHCACHE))
		return 0;
	blk_gen = hdr->blk_gen;
	half_norm2_x = hdr->half_norm2_x;
	scale_05 = hdr->inv_norm2_x;
	scale_res = hdr->sp.scale_res;
	err_coef_05 = hdr->sp.err_coef_res;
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

	if ((flags & HNSW_SPECTRAL_FLAG_R_ACTIVE) != 0 && qp->r_active && qp->num_pca_blocks > 0)
	{
		uint8		df_blks = (uint8) ((flags >> 2) & 7U);
		bool		df_b0_i8 = ((flags & (1U << 5)) != 0);
		float		var_top = 0.0f;

		if (unlikely(df_blks == 0 || df_blks > qp->num_pca_blocks))
			return 0;
		top_est = HnswSpectralEvalTopBlocksAvx2(qp, slot->payload, df_blks, df_b0_i8, &var_top);
		sigma2_top = sq->ks2 * var_top;
		res_ptr = slot->payload + HnswSpectralTopBytes(df_blks, df_b0_i8);
	}
	else
		res_ptr = slot->payload;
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
			sigma2_05 = qp->q_res_ks2_norm2 * err_coef_05 * omc05 + sigma2_top;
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
	sigma2 = qp->q_res_ks2_norm2 * err_coef_b1 * one_minus_cos2 + sigma2_top;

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
	st->sp_sigma2_top = sigma2_top;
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
				 l2_hdr->sp.mode_tag != (uint8) HNSW_DF_MODE_MORPHCACHE ||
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
	sigma2 = qp->q_res_ks2_norm2 * l2_err_coef * one_minus_cos2 + st->sp_sigma2_top;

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
	[HNSW_DF_MODE_MORPHCACHE] = {
		.mode = HNSW_DF_MODE_MORPHCACHE,
		.name = "morphcache",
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

/* ============================================================================
 * Shared MorphCache Helpers for Unified MorphCache
 * ============================================================================ */

#ifdef HNSW_DIST_FILTER_CAN_AVX2
static pg_noinline HNSW_DIST_FILTER_TARGET_AVX2 void
HnswSpectralPrepareQueryForRingAvx2(HnswDistFilterQuery *sq,
									Oid dbOid, RelFileNumber relNode,
									bool is_l2, bool is_halfvec,
									const Vector *queryVec)
{
	int			dim;
	float		q_in[HNSW_DIST_FILTER_MAX_DIM];
	const float *q_src;
	__m256		vnorm = _mm256_setzero_ps();
	float		norm2 = 0.0f;
	float		tmpf[8];
	int			i;

	sq->active = false;
	if (!hnsw_dist_filter_cpu_ok || queryVec == NULL)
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
	sq->is_ring = true;
	sq->filter_mode = HNSW_DF_MODE_MORPHCACHE;
	sq->ops = HnswDistFilterOpsGet(HNSW_DF_MODE_MORPHCACHE);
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

	HnswSpectralPrepareQueryAvx2(sq, q_src);
}

static pg_noinline HNSW_DIST_FILTER_TARGET_AVX2 bool
HnswSpectralEncodeMorphCacheL1L2Avx2(const HnswDistFilterQuery *sq,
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
							   uint8 *l2_plane_out, int *l2_bytes_out)
{
	int			dim = (int) sq->dim;
	int			nchunks = (int) sq->nchunks;
	int			padded = nchunks << 7;
	uint8		clamped_tier = HnswMorphCacheClampTier(dim, target_tier);
	int			res_bytes = (int) HnswMorphCacheTierResBytes(dim, clamped_tier);
	bool		want_l2 = (clamped_tier == HNSW_MORPHCACHE_TIER_L2);
	float		x_copy[HNSW_DIST_FILTER_MAX_DIM];
	float		x_work[HNSW_DIST_FILTER_MAX_DIM];
	float		x_res[HNSW_DIST_FILTER_MAX_DIM];
	float		x_rot[HNSW_DIST_FILTER_MAX_DIM];
	float		x_top[HNSW_SPECTRAL_RANK];
	__m256		vnorm = _mm256_setzero_ps();
	float		tmpf[8];
	float		norm2 = 0.0f;
	int			i;
	HnswSpectralRelState *rel;
	const HnswSpectralEpochData *ep = NULL;
	bool		r_active = false;
	uint8		num_pca_blocks = 0;
	bool		block0_i8 = false;
	bool		uses_mu = false;
	float		dot_x_mu = 0.0f;
	float		norm2_work;
	float		norm2_res;
	uint32		ep_id = 0;
	uint32		cslot = 0;
	uint8	   *res_dst;
	float		raw_ip1 = 0.0f;
	int			m_bits = res_bytes << 3;
	float		c_sub;

	*l1_bytes_out = 0;
	*l2_bytes_out = 0;
	*num_pca_blocks_out = 0;
	*block0_i8_out = false;

	if (unlikely(sq->is_halfvec))
	{
		const half *xh = (const half *) x_vec_raw;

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
		const float *xf = (const float *) x_vec_raw;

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

	if (unlikely((opt_validate && !calico_optimistic_validate(opt_entry, opt_ver)) ||
				 HnswDistFilterReadBlkGen(sq->rel_hash, blkno) != expected_blk_gen))
		return false;
	if (unlikely(norm2 <= 1e-20f))
		return false;

	if (observe_reservoir)
		HnswSpectralObserveVectorAvx2(sq->dbOid, sq->relNode, sq->dim, x_copy);

	norm2_work = norm2;
	rel = HnswSpectralGetRelState(sq->dbOid, sq->relNode, sq->dim, false);
	if (rel != NULL && rel->curr_epoch > 0)
	{
		uint32		idx = rel->active_epoch_idx;

		if (idx < HNSW_SPECTRAL_MAX_EPOCHS && rel->epochs[idx].valid)
			ep = &rel->epochs[idx];
	}

	if (ep != NULL && ep->valid)
	{
		ep_id = ep->epoch_id;
		num_pca_blocks = ep->r_active ? ep->num_pca_blocks : 0;
		block0_i8 = (num_pca_blocks > 0) ? ep->block0_i8 : false;
		r_active = (num_pca_blocks > 0);
		cslot = HnswSpectralEnsureLocalCacheAvx2(sq->dbOid, sq->relNode, dim, ep);
		if (ep->use_mu)
		{
			float		norm2_centered;

			dot_x_mu = HnswSpectralDotF32Avx2(x_copy, hnsw_sp_cache_mu[cslot], dim);
			norm2_centered = norm2 - 2.0f * dot_x_mu + ep->norm2_mu;
			uses_mu = (norm2_centered <= norm2 && norm2_centered > 1e-20f);
			if (uses_mu)
			{
				norm2_work = norm2_centered;
				HnswSpectralSubVecAvx2(x_copy, hnsw_sp_cache_mu[cslot], x_work, dim);
			}
			else
				memcpy(x_work, x_copy, (Size) dim * sizeof(float));
		}
		else
			memcpy(x_work, x_copy, (Size) dim * sizeof(float));
	}
	else
	{
		memcpy(x_work, x_copy, (Size) dim * sizeof(float));
	}

	if (r_active)
	{
		int			rank = (int) num_pca_blocks * HNSW_SPECTRAL_BLOCK_DIMS;
		uint32		blk_off;
		float		sub_e = 0.0f;

		/*
		 * Single fused L1D-resident pass: project x_work onto U_r and subtract
		 * exact unquantized x_top from x_work (strictly matching MorphCache
		 * spectral.rs, halving U_r bandwidth and avoiding L1D set conflicts).
		 */
		HnswSpectralProjectAndSubtractAvx2(x_work, hnsw_sp_cache_Ur[cslot],
										   hnsw_sp_cache_stride[cslot],
										   dim, rank, x_top, x_res);
		blk_off = HnswSpectralPackTopBlocksAvx2(x_top, num_pca_blocks, block0_i8, l1_out);
		res_dst = l1_out + blk_off;
		*l1_bytes_out = (int) blk_off + res_bytes;

		for (int k = 0; k < rank; k++)
			sub_e += x_top[k] * x_top[k];
		norm2_res = norm2_work - sub_e;
		if (unlikely(norm2_res <= 1e-12f))
		{
			norm2_res = HnswSpectralDotF32Avx2(x_res, x_res, dim);
			if (norm2_res < 0.0f)
				norm2_res = 0.0f;
		}
	}
	else
	{
		memcpy(x_res, x_work, (Size) dim * sizeof(float));
		res_dst = l1_out;
		*l1_bytes_out = res_bytes;
		norm2_res = norm2_work;
	}

	if (unlikely(norm2_res <= 1e-12f))
	{
		/* Pure-subspace vector (zero residual): store scale_res = 0 cleanly */
		memset(res_dst, 0, (Size) res_bytes);
		*half_norm2_out = 0.5f * norm2;
		*scale_res_out = 0.0f;
		*dot_x_mu_out = dot_x_mu;
		*norm2_res_out = 0.0f;
		*basis_epoch_out = (uint16) ep_id;
		*sp_flags_out = (uint8) ((r_active ? HNSW_SPECTRAL_FLAG_R_ACTIVE : 0U) |
								 (uses_mu ? HNSW_SPECTRAL_FLAG_USES_MU : 0U));
		*num_pca_blocks_out = num_pca_blocks;
		*block0_i8_out = block0_i8;
		return true;
	}

	HnswDistFilterRotateVecAvx2(dim, x_res, x_rot, nchunks);
	HnswSpectralPack1BitBytesAvx2(x_rot, padded, res_bytes, res_dst, &raw_ip1);
	if (unlikely(raw_ip1 <= 1e-12f))
		return false;
	c_sub = raw_ip1 / sqrtf(norm2_res * (float) m_bits);
	if (unlikely(c_sub <= 1e-6f || c_sub >= 0.999999f))
		return false;

	*half_norm2_out = 0.5f * norm2;
	*scale_res_out = norm2_res / raw_ip1;
	*dot_x_mu_out = dot_x_mu;
	*norm2_res_out = norm2_res;
	*basis_epoch_out = (uint16) ep_id;
	*sp_flags_out = (uint8) ((r_active ? HNSW_SPECTRAL_FLAG_R_ACTIVE : 0U) |
							 (uses_mu ? HNSW_SPECTRAL_FLAG_USES_MU : 0U));
	*num_pca_blocks_out = num_pca_blocks;
	*block0_i8_out = block0_i8;

	if (want_l2 && l2_hdr_out != NULL && l2_plane_out != NULL)
	{
		float		sigma = sqrtf(norm2_res / (float) padded);
		float		raw_ip2 = 0.0f;
		float		norm2_sub2 = 0.0f;

		/* Exact Gaussian Lloyd-Max 2-bit threshold: 4 * delta = 0.9816 * sigma */
		HnswSpectralPackMorphCacheL2BytesAvx2(x_rot, padded, res_bytes,
										sigma * 0.2454f,
										l2_plane_out, &raw_ip2, &norm2_sub2);
		if (likely(raw_ip2 > 1e-12f && norm2_sub2 > 1.0f))
		{
			float		c2 = raw_ip2 / sqrtf(norm2_res * norm2_sub2);

			if (likely(c2 > 1e-6f && c2 < 0.999999f))
			{
				float		eff_c2 = c2 * c2;

				l2_hdr_out->scale_l2 = norm2_res / raw_ip2;
				l2_hdr_out->err_coef_l2 = norm2_res * (1.0f - eff_c2) / (eff_c2 * (float) (padded - 1));
				*l2_bytes_out = res_bytes;
			}
		}
	}

	return true;
}

static pg_noinline HNSW_DIST_FILTER_TARGET_AVX2 bool
HnswSpectralEvalMorphCacheL1Avx2(HnswDistFilterQuery *sq,
						   uint16 basis_epoch, uint8 sp_flags,
						   uint8 tier,
						   uint8 num_pca_blocks, bool block0_i8,
						   float half_norm2_x,
						   float scale_res,
						   float dot_x_mu, float norm2_res,
						   const uint8 *l1_payload,
						   HnswMorphCacheL1State *st_out,
						   float *dist_hat_out, float *sigma_out)
{
	uint32		qslot = (uint32) basis_epoch % HNSW_SPECTRAL_MAX_EPOCHS;
	HnswSpectralQueryEpoch *qcand = &sq->sp_epochs[qslot];
	const HnswSpectralQueryEpoch *qp;
	const uint8 *res_ptr;
	float		top_est = 0.0f;
	float		var_dot_top = 0.0f;
	float		mu_term;
	float		mu_plus_top;
	int			padded = (int) sq->nchunks << 7;
	uint8		clamped_tier = HnswMorphCacheClampTier((int) sq->dim, tier);
	int			res_bytes = (int) HnswMorphCacheTierResBytes((int) sq->dim, clamped_tier);
	int			m_bits = res_bytes << 3;
	int32		dot_b1;
	float		res_est;
	float		dot_est;
	float		err_coef_b1;
	float		cos2;
	float		one_minus_cos2;
	float		var_dot;
	float		sigma_dot;
	float		d_hat;
	float		sigma_d;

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
			{
				/*
				 * Pure rotated-residual records (no U_r and no mu) are completely
				 * independent of any retired basis epoch and can always evaluate
				 * against epoch-0 without forcing a disk miss.
				 */
				if ((sp_flags & (HNSW_SPECTRAL_FLAG_R_ACTIVE | HNSW_SPECTRAL_FLAG_USES_MU)) == 0 &&
					num_pca_blocks == 0)
				{
					qcand = &sq->sp_epochs[0];
					if (qcand->valid && qcand->epoch == 0U)
					{
						qp = qcand;
						goto have_qp;
					}
				}
				else
					return false;
			}
		}
		if (!HnswSpectralPrepareEpochAvx2(sq, ep, qcand))
			return false;
		qp = qcand;
	}

have_qp:
	if (num_pca_blocks > 0)
	{
		if (unlikely(!qp->r_active || qp->num_pca_blocks != num_pca_blocks ||
					 qp->block0_i8 != block0_i8))
			return false;
		top_est = HnswSpectralEvalTopBlocksAvx2(qp, l1_payload, num_pca_blocks, block0_i8,
												&var_dot_top);
		res_ptr = l1_payload + HnswSpectralTopBytes(num_pca_blocks, block0_i8);
	}
	else
		res_ptr = l1_payload;

	{
		bool		x_uses_mu = ((sp_flags & HNSW_SPECTRAL_FLAG_USES_MU) != 0);

		mu_term = (qp->q_uses_mu ? dot_x_mu : 0.0f) +
			(x_uses_mu ? qp->q_dot_mu : 0.0f) -
			((qp->q_uses_mu && x_uses_mu) ? qp->norm2_mu : 0.0f);
	}
	mu_plus_top = mu_term + top_est;

	if (unlikely(scale_res == 0.0f))
	{
		dot_b1 = 0;
		res_est = 0.0f;
		dot_est = mu_plus_top;
		var_dot = var_dot_top;
	}
	else
	{
		dot_b1 = hnsw_dist_filter_cpu_vnni
			? HnswDistFilterDot1BitBytesVnni(qp->q_res_i8, res_ptr, res_bytes)
			: HnswDistFilterDot1BitBytesAvx2(qp->q_res_i8, res_ptr, res_bytes);

		res_est = qp->q_scale_res * (float) ((dot_b1 << 1) - qp->C_q_tier[clamped_tier]) * scale_res;
		dot_est = mu_plus_top + res_est;
		err_coef_b1 = ((float) m_bits * scale_res * scale_res - norm2_res) / (float) (padded - 1);
		if (err_coef_b1 < 0.0f)
			err_coef_b1 = 0.0f;

		cos2 = (res_est * res_est) / (qp->q_res_norm2 * norm2_res + 1e-20f);
		one_minus_cos2 = 1.0f - cos2;
		if (one_minus_cos2 < 0.05f)
			one_minus_cos2 = 0.05f;
		var_dot = qp->q_res_norm2 * err_coef_b1 * one_minus_cos2 + var_dot_top;
	}
	sigma_dot = (var_dot > 0.0f) ? sqrtf(var_dot) : 0.0f;

	if (sq->is_l2)
	{
		d_hat = sq->norm2_q + 2.0f * half_norm2_x - 2.0f * dot_est;
		if (d_hat < 0.0f)
			d_hat = 0.0f;
		sigma_d = 2.0f * sigma_dot;
	}
	else
	{
		d_hat = -dot_est;
		sigma_d = sigma_dot;
	}

	if (st_out != NULL)
	{
		st_out->qp = qp;
		st_out->mu_plus_top = mu_plus_top;
		st_out->var_dot_top = var_dot_top;
		st_out->half_norm2_x = half_norm2_x;
		st_out->norm2_res = norm2_res;
		st_out->dot_b1 = dot_b1;
	}

	*dist_hat_out = d_hat;
	*sigma_out = sigma_d;
	return true;
}

static pg_noinline HNSW_DIST_FILTER_TARGET_AVX2 void
HnswSpectralEvalMorphCacheL2Avx2(const HnswDistFilterQuery *sq,
						   const HnswMorphCacheL1State *st,
						   const HnswMorphCacheL2Hdr *l2_hdr,
						   const uint8 *l2_plane,
						   float *dist_hat_out, float *sigma_out)
{
	const HnswSpectralQueryEpoch *qp = st->qp;
	int			l1_bytes = (int) HnswMorphCacheTierResBytes((int) sq->dim, HNSW_MORPHCACHE_TIER_L1);
	int32		dot_b2 = hnsw_dist_filter_cpu_vnni
		? HnswDistFilterDot1BitBytesVnni(qp->q_res_i8, l2_plane, l1_bytes)
		: HnswDistFilterDot1BitBytesAvx2(qp->q_res_i8, l2_plane, l1_bytes);
	int32		dot_2b = (st->dot_b1 << 1) + dot_b2;
	float		res_est_2 = qp->q_scale_res * ((float) dot_2b - 1.5f * (float) qp->C_q) * l2_hdr->scale_l2;
	float		dot_est = st->mu_plus_top + res_est_2;
	float		cos2 = (res_est_2 * res_est_2) / (qp->q_res_norm2 * st->norm2_res + 1e-20f);
	float		one_minus_cos2 = 1.0f - cos2;
	float		var_dot;
	float		sigma_dot;
	float		d_hat;
	float		sigma_d;

	if (one_minus_cos2 < 0.05f)
		one_minus_cos2 = 0.05f;
	var_dot = qp->q_res_norm2 * l2_hdr->err_coef_l2 * one_minus_cos2 + st->var_dot_top;
	sigma_dot = (var_dot > 0.0f) ? sqrtf(var_dot) : 0.0f;

	if (sq->is_l2)
	{
		d_hat = sq->norm2_q + 2.0f * st->half_norm2_x - 2.0f * dot_est;
		if (d_hat < 0.0f)
			d_hat = 0.0f;
		sigma_d = 2.0f * sigma_dot;
	}
	else
	{
		d_hat = -dot_est;
		sigma_d = sigma_dot;
	}

	*dist_hat_out = d_hat;
	*sigma_out = sigma_d;
}
#endif

void
HnswSpectralPrepareQueryForRing(HnswDistFilterQuery *sq,
								Oid dbOid, RelFileNumber relNode,
								bool is_l2, bool is_halfvec,
								const Vector *queryVec)
{
#ifdef HNSW_DIST_FILTER_CAN_AVX2
	if (likely(hnsw_dist_filter_cpu_ok))
	{
		HnswSpectralPrepareQueryForRingAvx2(sq, dbOid, relNode, is_l2, is_halfvec, queryVec);
		return;
	}
#endif
	sq->active = false;
}

bool
HnswSpectralEncodeMorphCacheL1L2(const HnswDistFilterQuery *sq,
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
						   uint8 *l2_plane_out, int *l2_bytes_out)
{
#ifdef HNSW_DIST_FILTER_CAN_AVX2
	if (likely(hnsw_dist_filter_cpu_ok))
		return HnswSpectralEncodeMorphCacheL1L2Avx2(sq, x_vec_raw,
											  opt_entry, opt_ver, opt_validate,
											  blkno, expected_blk_gen,
											  target_tier, observe_reservoir,
											  half_norm2_out, scale_res_out,
											  dot_x_mu_out, norm2_res_out,
											  basis_epoch_out, sp_flags_out,
											  num_pca_blocks_out, block0_i8_out,
											  l1_out, l1_bytes_out,
											  l2_hdr_out, l2_plane_out, l2_bytes_out);
#endif
	return false;
}

bool
HnswSpectralResolveEpoch8(Oid dbOid, RelFileNumber relNode,
						  uint16 dim, uint32 curr_epoch,
						  uint8 ep8, uint16 *epoch_out)
{
	HnswSpectralRelState *rel;

	if (ep8 == 0)
	{
		*epoch_out = 0;
		return true;
	}
	if (curr_epoch > 0 && ep8 == (uint8) (((curr_epoch - 1U) % 255U) + 1U))
	{
		*epoch_out = (uint16) curr_epoch;
		return true;
	}
	rel = HnswSpectralGetRelState(dbOid, relNode, dim, false);
	if (rel != NULL)
	{
		for (int i = 0; i < HNSW_SPECTRAL_MAX_EPOCHS; i++)
		{
			if (rel->epochs[i].valid)
			{
				uint32		eid = rel->epochs[i].epoch_id;

				if (eid > 0 && ep8 == (uint8) (((eid - 1U) % 255U) + 1U))
				{
					*epoch_out = (uint16) eid;
					return true;
				}
			}
		}
	}
	return false;
}

bool
HnswSpectralEvalMorphCacheL1(HnswDistFilterQuery *sq,
					   uint16 basis_epoch, uint8 sp_flags,
					   uint8 tier,
					   uint8 num_pca_blocks, bool block0_i8,
					   float half_norm2_x,
					   float scale_res,
					   float dot_x_mu, float norm2_res,
					   const uint8 *l1_payload,
					   HnswMorphCacheL1State *st_out,
					   float *dist_hat_out, float *sigma_out)
{
#ifdef HNSW_DIST_FILTER_CAN_AVX2
	if (likely(hnsw_dist_filter_cpu_ok))
		return HnswSpectralEvalMorphCacheL1Avx2(sq, basis_epoch, sp_flags,
										  tier, num_pca_blocks, block0_i8,
										  half_norm2_x, scale_res,
										  dot_x_mu, norm2_res,
										  l1_payload, st_out,
										  dist_hat_out, sigma_out);
#endif
	return false;
}

void
HnswSpectralEvalMorphCacheL2(const HnswDistFilterQuery *sq,
					   const HnswMorphCacheL1State *st,
					   const HnswMorphCacheL2Hdr *l2_hdr,
					   const uint8 *l2_plane,
					   float *dist_hat_out, float *sigma_out)
{
#ifdef HNSW_DIST_FILTER_CAN_AVX2
	if (likely(hnsw_dist_filter_cpu_ok))
		HnswSpectralEvalMorphCacheL2Avx2(sq, st, l2_hdr, l2_plane, dist_hat_out, sigma_out);
#endif
}

#ifdef HNSW_DIST_FILTER_CAN_AVX2
static pg_noinline HNSW_DIST_FILTER_TARGET_AVX2 const HnswSpectralQueryEpoch *
HnswMorphCacheResolveSlowQueryEpochAvx2(HnswDistFilterQuery *sq, uint8 ep8, uint8 sp_flags,
								  uint16 *basis_epoch_out)
{
	uint16		basis_epoch = 0;
	uint32		qslot;
	HnswSpectralQueryEpoch *qcand;
	const HnswSpectralEpochData *ep = NULL;

	if (!HnswSpectralResolveEpoch8(sq->dbOid, sq->relNode, sq->dim,
								   sq->sp_curr_epoch, ep8, &basis_epoch))
	{
		if ((sp_flags & (HNSW_SPECTRAL_FLAG_R_ACTIVE | HNSW_SPECTRAL_FLAG_USES_MU)) == 0)
			basis_epoch = 0;
		else
			return NULL;
	}

	*basis_epoch_out = basis_epoch;
	qslot = (uint32) basis_epoch % HNSW_SPECTRAL_MAX_EPOCHS;
	qcand = &sq->sp_epochs[qslot];
	if (likely(qcand->valid && qcand->epoch == (uint32) basis_epoch))
		return qcand;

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
		{
			if ((sp_flags & (HNSW_SPECTRAL_FLAG_R_ACTIVE | HNSW_SPECTRAL_FLAG_USES_MU)) == 0)
			{
				qcand = &sq->sp_epochs[0];
				if (qcand->valid && qcand->epoch == 0U)
					return qcand;
			}
			else
				return NULL;
		}
	}
	if (!HnswSpectralPrepareEpochAvx2(sq, ep, qcand))
		return NULL;
	return qcand;
}

/*
 * Batched, zero-memcpy, progressive-0.5-bit early-exit MorphCache hit scorer.
 * Reads directly from ring_base + phys (protected by the 64KB quarantine guard
 * band, 4KB zero tail guard, and post-read tail_off barrier) and prunes >80%
 * of non-improving neighbors without second-half dot products, L2 reads, or sqrtf().
 */
#define HNSW_MORPHCACHE_DEFINE_EVAL_HIT_BATCH(FN_NAME, ATTR, DOT_PLANE_FN, DOT_BYTES_FN) \
static pg_noinline ATTR void \
FN_NAME(HnswDistFilterQuery *sq, \
		const BlockNumber *blknos, \
		const OffsetNumber *offnos, \
		const HnswMorphCacheDirHit *dir_hits, \
		const uint8 *hit_idxs, \
		int n_hits, \
		float cutoff_dist, \
		bool have_cutoff, \
		bool mark_hits, \
		HnswMorphCacheBatchAccept *acc_out, \
		int *n_acc_out, \
		uint8 *late_idxs_out, \
		int *n_late_out, \
		uint32 *code_hits_out, \
		uint32 *l2_evals_out, \
		uint32 *subbit_evals_out) \
{ \
	HnswMorphCacheCtrl *ctrl = hnsw_morphcache_ctrl; \
	const uint8 *ring_base = HnswMorphCacheGetRingBase(); \
	const uint64 ring_cap = ctrl->ring_cap; \
	const uint16 dim = sq->dim; \
	const int	padded = (int) sq->nchunks << 7; \
	const float inv_padded_m1 = 1.0f / (float) (padded - 1); \
	const int	l1_bytes = (int) HnswMorphCacheTierResBytes((int) dim, HNSW_MORPHCACHE_TIER_L1); \
	const bool	is_l2 = sq->is_l2; \
	const float half_q_minus_cutoff = 0.5f * (sq->norm2_q - cutoff_dist); \
	const uint8 curr_ep8 = HnswMorphCachePackEpoch8(sq->sp_curr_epoch); \
	const HnswSpectralQueryEpoch *curr_qp = &sq->sp_epochs[sq->sp_curr_epoch % HNSW_SPECTRAL_MAX_EPOCHS]; \
	const bool	curr_qp_ok = (curr_qp->valid && curr_qp->epoch == sq->sp_curr_epoch); \
	uint64		tail_before; \
	int			n_acc = 0; \
	int			n_late = 0; \
	uint32		code_hits = 0; \
	uint32		l2_evals = 0; \
	uint32		subbit_evals = 0; \
	pg_read_barrier(); \
	tail_before = pg_atomic_read_u64(&ctrl->tail_off); \
	for (int k = 0; k < n_hits; k++) \
	{ \
		uint8		j = hit_idxs[k]; \
		BlockNumber blkno = blknos[j]; \
		OffsetNumber offno = offnos[j]; \
		uint64		meta = dir_hits[j].meta; \
		uint64		ring_off = HnswMorphCacheMetaOff(meta); \
		uint32		rec_bytes = HnswMorphCacheMetaRecBytes(meta); \
		uint64		phys; \
		const uint8 *rec_ptr; \
		HnswMorphCacheRecHdr hdr; \
		uint32		fw; \
		uint8		sp_flags; \
		uint8		rec_tier; \
		uint8		rec_pca_blocks; \
		bool		rec_block0_i8; \
		uint8		ep8; \
		uint16		basis_epoch; \
		uint64		cur_gen; \
		const HnswSpectralQueryEpoch *qp; \
		uint32		l1_sec_bytes; \
		uint32		extra_off; \
		float		half_norm2_x; \
		float		dot_x_mu; \
		float		norm2_res; \
		float		scale_res; \
		const uint8 *l1_ptr; \
		const uint8 *res_ptr; \
		float		top_est = 0.0f; \
		float		var_dot_top = 0.0f; \
		float		mu_term; \
		float		mu_plus_top; \
		float		target_dot; \
		uint8		clamped_tier; \
		int			res_bytes; \
		int			m_bits; \
		int32		dot_b1; \
		float		res_est; \
		float		dot_est; \
		float		var_dot = 0.0f; \
		bool		used_l2 = false; \
		if (k + 2 < n_hits) \
		{ \
			uint8		j_pf = hit_idxs[k + 2]; \
			__builtin_prefetch(&hnsw_dist_filter_blk_gen[HnswDistFilterBlkGenIdx(sq->rel_hash, blknos[j_pf])], 0, 3); \
		} \
		if (unlikely(ring_off < tail_before || \
					 rec_bytes < sizeof(HnswMorphCacheRecHdr) || \
					 rec_bytes > HNSW_MORPHCACHE_MAX_REC_BYTES)) \
		{ \
			late_idxs_out[n_late++] = j; \
			continue; \
		} \
		phys = HnswMorphCachePhysOff(ring_off, ring_cap); \
		if (unlikely(phys + rec_bytes > ring_cap)) \
		{ \
			late_idxs_out[n_late++] = j; \
			continue; \
		} \
		rec_ptr = ring_base + phys; \
		memcpy(&hdr, rec_ptr, sizeof(HnswMorphCacheRecHdr)); \
		fw = hdr.frame_word; \
		if (unlikely(!HnswMorphCacheFrameIsRec(fw) || \
					 HnswMorphCacheFrameRecBytes(fw) != rec_bytes || \
					 HnswMorphCacheFrameIsL2(fw) != is_l2 || \
					 hdr.dbOid != sq->dbOid || \
					 hdr.relNode != sq->relNode || \
					 hdr.blkno != blkno || \
					 hdr.offno != offno || \
					 hdr.dim != dim)) \
		{ \
			late_idxs_out[n_late++] = j; \
			continue; \
		} \
		ep8 = HnswMorphCacheNbMetaEpoch8(hdr.nb_meta); \
		if (unlikely(ep8 == 0 && sq->sp_curr_epoch > 0)) \
		{ \
			late_idxs_out[n_late++] = j; \
			continue; \
		} \
		cur_gen = HnswDistFilterReadBlkGen(sq->rel_hash, blkno); \
		if (unlikely((cur_gen & UINT64CONST(0xFFFF)) != 0 || \
					 (uint16) (cur_gen >> 16) != hdr.elem_gen16)) \
		{ \
			late_idxs_out[n_late++] = j; \
			continue; \
		} \
		sp_flags = HnswMorphCacheFrameSpFlags(fw); \
		rec_tier = HnswMorphCacheFrameTier(fw); \
		rec_pca_blocks = HnswMorphCacheFramePcaBlocks(fw); \
		rec_block0_i8 = HnswMorphCacheFrameBlock0I8(fw); \
		if (likely(ep8 == curr_ep8 && curr_qp_ok)) \
		{ \
			qp = curr_qp; \
			basis_epoch = (uint16) sq->sp_curr_epoch; \
		} \
		else \
		{ \
			qp = HnswMorphCacheResolveSlowQueryEpochAvx2(sq, ep8, sp_flags, &basis_epoch); \
			if (unlikely(qp == NULL)) \
			{ \
				late_idxs_out[n_late++] = j; \
				continue; \
			} \
		} \
		l1_sec_bytes = HnswMorphCacheL1SectionBytesFromFrame(fw, dim); \
		if (unlikely((uint32) sizeof(HnswMorphCacheRecHdr) + l1_sec_bytes > rec_bytes)) \
		{ \
			late_idxs_out[n_late++] = j; \
			continue; \
		} \
		extra_off = (uint32) sizeof(HnswMorphCacheRecHdr); \
		if (is_l2) \
		{ \
			half_norm2_x = hdr.scalar0; \
			memcpy(&dot_x_mu, rec_ptr + extra_off, sizeof(float)); \
			extra_off += sizeof(float); \
		} \
		else \
		{ \
			half_norm2_x = 0.0f; \
			dot_x_mu = hdr.scalar0; \
		} \
		norm2_res = HnswMorphCacheBf16ToFloat(hdr.norm2_res_bf16); \
		scale_res = hdr.scale_res; \
		l1_ptr = rec_ptr + extra_off; \
		if (rec_pca_blocks > 0) \
		{ \
			if (unlikely(!qp->r_active || qp->num_pca_blocks != rec_pca_blocks || \
						 qp->block0_i8 != rec_block0_i8)) \
			{ \
				late_idxs_out[n_late++] = j; \
				continue; \
			} \
			top_est = HnswSpectralEvalTopBlocksAvx2(qp, l1_ptr, rec_pca_blocks, rec_block0_i8, \
													&var_dot_top); \
			res_ptr = l1_ptr + HnswSpectralTopBytes(rec_pca_blocks, rec_block0_i8); \
		} \
		else \
			res_ptr = l1_ptr; \
		{ \
			bool		x_uses_mu = ((sp_flags & HNSW_SPECTRAL_FLAG_USES_MU) != 0); \
			mu_term = (qp->q_uses_mu ? dot_x_mu : 0.0f) + \
				(x_uses_mu ? qp->q_dot_mu : 0.0f) - \
				((qp->q_uses_mu && x_uses_mu) ? qp->norm2_mu : 0.0f); \
		} \
		mu_plus_top = mu_term + top_est; \
		target_dot = is_l2 ? (half_q_minus_cutoff + half_norm2_x) : (-cutoff_dist); \
		clamped_tier = HnswMorphCacheClampTier((int) dim, rec_tier); \
		res_bytes = (int) HnswMorphCacheTierResBytes((int) dim, clamped_tier); \
		m_bits = res_bytes << 3; \
		if (unlikely(scale_res == 0.0f)) \
		{ \
			dot_b1 = 0; \
			res_est = 0.0f; \
			dot_est = mu_plus_top; \
		} \
		else if (have_cutoff && rec_tier >= HNSW_MORPHCACHE_TIER_L1 && qp->prog_chunks1 > 0) \
		{ \
			int			p_chunks = (int) qp->prog_chunks1; \
			int			p_bytes = p_chunks << 5; \
			int32		dot_p = DOT_PLANE_FN(qp->q_res_i8, res_ptr, p_chunks); \
			float		scale_p = scale_res * qp->prog_scale_mult; \
			float		res_est_p = qp->q_scale_res * (float) ((dot_p << 1) - qp->C_q_prog) * scale_p; \
			float		margin_p = target_dot - (mu_plus_top + res_est_p); \
			if (margin_p > 0.0f) \
			{ \
				float		err_p = ((float) (p_chunks << 8) * scale_p * scale_p - norm2_res) * inv_padded_m1; \
				float		cos2_p = (res_est_p * res_est_p) / (qp->q_res_norm2 * norm2_res + 1e-20f); \
				float		omc_p = 1.0f - cos2_p; \
				float		var_p; \
				if (err_p < 0.0f) \
					err_p = 0.0f; \
				if (omc_p < 0.05f) \
					omc_p = 0.05f; \
				var_p = qp->q_res_norm2 * err_p * omc_p + var_dot_top; \
				if (margin_p * margin_p >= 4.0f * var_p) \
				{ \
					pg_read_barrier(); \
					if (unlikely(ring_off < pg_atomic_read_u64(&ctrl->tail_off))) \
					{ \
						late_idxs_out[n_late++] = j; \
						continue; \
					} \
					if (mark_hits) \
						HnswMorphCacheMarkDirHit(dir_hits[j].set_idx, dir_hits[j].way, meta, false); \
					code_hits++; \
					continue; \
				} \
			} \
			dot_b1 = dot_p + DOT_BYTES_FN(qp->q_res_i8 + (p_chunks << 8), \
										  res_ptr + p_bytes, \
										  l1_bytes - p_bytes); \
		} \
		else \
		{ \
			dot_b1 = DOT_BYTES_FN(qp->q_res_i8, res_ptr, res_bytes); \
		} \
		res_est = qp->q_scale_res * (float) ((dot_b1 << 1) - qp->C_q_tier[clamped_tier]) * scale_res; \
		dot_est = mu_plus_top + res_est; \
		if (have_cutoff && dot_est <= target_dot) \
		{ \
			if (rec_tier != HNSW_MORPHCACHE_TIER_L2) \
			{ \
				pg_read_barrier(); \
				if (unlikely(ring_off < pg_atomic_read_u64(&ctrl->tail_off))) \
				{ \
					late_idxs_out[n_late++] = j; \
					continue; \
				} \
				if (mark_hits) \
					HnswMorphCacheMarkDirHit(dir_hits[j].set_idx, dir_hits[j].way, meta, false); \
				code_hits++; \
				if (rec_tier < HNSW_MORPHCACHE_TIER_L1) \
					subbit_evals++; \
				continue; \
			} \
			{ \
				float		err_b1 = ((float) m_bits * scale_res * scale_res - norm2_res) * inv_padded_m1; \
				float		cos2 = (res_est * res_est) / (qp->q_res_norm2 * norm2_res + 1e-20f); \
				float		omc = 1.0f - cos2; \
				float		margin1 = target_dot - dot_est; \
				if (err_b1 < 0.0f) \
					err_b1 = 0.0f; \
				if (omc < 0.05f) \
					omc = 0.05f; \
				var_dot = qp->q_res_norm2 * err_b1 * omc + var_dot_top; \
				if (margin1 * margin1 > 4.0f * var_dot) \
				{ \
					pg_read_barrier(); \
					if (unlikely(ring_off < pg_atomic_read_u64(&ctrl->tail_off))) \
					{ \
						late_idxs_out[n_late++] = j; \
						continue; \
					} \
					if (mark_hits) \
						HnswMorphCacheMarkDirHit(dir_hits[j].set_idx, dir_hits[j].way, meta, false); \
					code_hits++; \
					continue; \
				} \
			} \
		} \
		if (rec_tier == HNSW_MORPHCACHE_TIER_L2 && scale_res > 0.0f) \
		{ \
			uint32		l2_off = (uint32) sizeof(HnswMorphCacheRecHdr) + l1_sec_bytes; \
			uint32		l2_tot = (uint32) sizeof(HnswMorphCacheL2Hdr) + (uint32) l1_bytes; \
			if (likely(l2_off + l2_tot <= rec_bytes)) \
			{ \
				HnswMorphCacheL2Hdr l2_hdr; \
				int32		dot_b2; \
				int32		dot_2b; \
				float		res_est_2; \
				float		cos2_2; \
				float		omc_2; \
				memcpy(&l2_hdr, rec_ptr + l2_off, sizeof(HnswMorphCacheL2Hdr)); \
				dot_b2 = DOT_BYTES_FN(qp->q_res_i8, rec_ptr + l2_off + sizeof(HnswMorphCacheL2Hdr), l1_bytes); \
				dot_2b = (dot_b1 << 1) + dot_b2; \
				res_est_2 = qp->q_scale_res * ((float) dot_2b - 1.5f * (float) qp->C_q) * l2_hdr.scale_l2; \
				dot_est = mu_plus_top + res_est_2; \
				used_l2 = true; \
				if (have_cutoff && dot_est <= target_dot) \
				{ \
					pg_read_barrier(); \
					if (unlikely(ring_off < pg_atomic_read_u64(&ctrl->tail_off))) \
					{ \
						late_idxs_out[n_late++] = j; \
						continue; \
					} \
					if (mark_hits) \
						HnswMorphCacheMarkDirHit(dir_hits[j].set_idx, dir_hits[j].way, meta, false); \
					code_hits++; \
					l2_evals++; \
					continue; \
				} \
				cos2_2 = (res_est_2 * res_est_2) / (qp->q_res_norm2 * norm2_res + 1e-20f); \
				omc_2 = 1.0f - cos2_2; \
				if (omc_2 < 0.05f) \
					omc_2 = 0.05f; \
				var_dot = qp->q_res_norm2 * l2_hdr.err_coef_l2 * omc_2 + var_dot_top; \
			} \
		} \
		if (!used_l2) \
		{ \
			float		err_b1 = ((float) m_bits * scale_res * scale_res - norm2_res) * inv_padded_m1; \
			float		cos2 = (res_est * res_est) / (qp->q_res_norm2 * norm2_res + 1e-20f); \
			float		omc = 1.0f - cos2; \
			if (err_b1 < 0.0f) \
				err_b1 = 0.0f; \
			if (omc < 0.05f) \
				omc = 0.05f; \
			var_dot = qp->q_res_norm2 * err_b1 * omc + var_dot_top; \
		} \
		pg_read_barrier(); \
		if (unlikely(ring_off < pg_atomic_read_u64(&ctrl->tail_off))) \
		{ \
			late_idxs_out[n_late++] = j; \
			continue; \
		} \
		if (mark_hits) \
			HnswMorphCacheMarkDirHit(dir_hits[j].set_idx, dir_hits[j].way, meta, false); \
		code_hits++; \
		if (used_l2) \
			l2_evals++; \
		if (rec_tier < HNSW_MORPHCACHE_TIER_L1) \
			subbit_evals++; \
		{ \
			float		sigma_dot = (var_dot > 0.0f) ? sqrtf(var_dot) : 0.0f; \
			float		d_hat; \
			float		sigma_d; \
			HnswMorphCacheBatchAccept *ao = &acc_out[n_acc++]; \
			if (is_l2) \
			{ \
				d_hat = sq->norm2_q + 2.0f * half_norm2_x - 2.0f * dot_est; \
				if (d_hat < 0.0f) \
					d_hat = 0.0f; \
				sigma_d = 2.0f * sigma_dot; \
			} \
			else \
			{ \
				d_hat = -dot_est; \
				sigma_d = sigma_dot; \
			} \
			ao->idx = j; \
			ao->ev.dist_hat = d_hat; \
			ao->ev.sigma = sigma_d; \
			ao->ev.neighborPage = hdr.neighborPage; \
			ao->ev.neighborOffno = HnswMorphCacheNbMetaOffno(hdr.nb_meta); \
			ao->ev.level = HnswMorphCacheNbMetaLevel(hdr.nb_meta); \
			ao->ev.version = HnswMorphCacheNbMetaVersion(hdr.nb_meta); \
			ao->ev.tier = rec_tier; \
			ao->ev.has_adj = ((sp_flags & HNSW_MORPHCACHE_FLAG_HAS_ADJ) != 0); \
			ao->ev.used_l2 = used_l2; \
			ao->ev.stale_epoch = ((uint32) basis_epoch < sq->sp_curr_epoch); \
		} \
	} \
	*n_acc_out = n_acc; \
	*n_late_out = n_late; \
	*code_hits_out += code_hits; \
	*l2_evals_out += l2_evals; \
	*subbit_evals_out += subbit_evals; \
}

HNSW_MORPHCACHE_DEFINE_EVAL_HIT_BATCH(HnswMorphCacheEvalHitBatchAvx2, HNSW_DIST_FILTER_TARGET_AVX2, HnswDistFilterDot1BitPlaneAvx2, HnswDistFilterDot1BitBytesAvx2)
HNSW_MORPHCACHE_DEFINE_EVAL_HIT_BATCH(HnswMorphCacheEvalHitBatchVnni, HNSW_DIST_FILTER_TARGET_VNNI, HnswDistFilterDot1BitPlaneVnni, HnswDistFilterDot1BitBytesVnni)
#endif

void
HnswMorphCacheEvalHitBatch(HnswDistFilterQuery *sq,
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
					 uint32 *subbit_evals_out)
{
#ifdef HNSW_DIST_FILTER_CAN_AVX2
	if (likely(hnsw_dist_filter_cpu_ok))
	{
		if (hnsw_dist_filter_cpu_vnni)
			HnswMorphCacheEvalHitBatchVnni(sq, blknos, offnos, dir_hits, hit_idxs, n_hits,
									 cutoff_dist, have_cutoff, mark_hits,
									 acc_out, n_acc_out, late_idxs_out, n_late_out,
									 code_hits_out, l2_evals_out, subbit_evals_out);
		else
			HnswMorphCacheEvalHitBatchAvx2(sq, blknos, offnos, dir_hits, hit_idxs, n_hits,
									 cutoff_dist, have_cutoff, mark_hits,
									 acc_out, n_acc_out, late_idxs_out, n_late_out,
									 code_hits_out, l2_evals_out, subbit_evals_out);
		return;
	}
#endif
	*n_acc_out = 0;
	for (int k = 0; k < n_hits; k++)
		late_idxs_out[k] = hit_idxs[k];
	*n_late_out = n_hits;
}
