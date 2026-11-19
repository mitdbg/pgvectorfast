/* Lockless blk_gen + Calico-validated 3-stage [b3 | b2 | lo2] 4-bit RaBitQ distance filter cache. */
#include "postgres.h"

#include <math.h>

#include "calico_internal.h"
#include "hnswdistfilter.h"
#include "vector_simd.h"
#include "miscadmin.h"
#include "storage/bufmgr.h"
#include "storage/ipc.h"
#include "storage/shmem.h"

StaticAssertDecl(sizeof(HnswDistFilterBucketTags) == 64,
				 "HnswDistFilterBucketTags must occupy one 64B cache line");
StaticAssertDecl(sizeof(HnswDistFilterSlot) == 832,
				 "HnswDistFilterSlot must be 832B (13 cache lines)");

bool		hnsw_enable_dist_filter = true;
int			hnsw_dist_filter_cache_mb = -1;
bool		hnsw_dist_filter_cpu_ok = false;
bool		hnsw_dist_filter_cpu_vnni = false;
HnswDistFilterBucketTags *hnsw_dist_filter_tags = NULL;
HnswDistFilterSlot *hnsw_dist_filter_slots = NULL;
pg_atomic_uint64 *hnsw_dist_filter_blk_gen = NULL;
uint32		hnsw_dist_filter_bucket_mask = 0;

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
	uint32		buckets = 0;

	if (!hnsw_enable_dist_filter || hnsw_dist_filter_cache_mb == 0)
		return 0;

	if (hnsw_dist_filter_cache_mb < 0)
	{
		Size		buf_bytes = (Size) NBuffers * (Size) BLCKSZ;

		/* Auto-disable for < 4 GiB buffer pools so OOM runs pay 0 memory. */
		if (buf_bytes < ((Size) 4ULL << 30))
			return 0;
		if (buf_bytes >= ((Size) 8ULL << 30))
			return 131072U;		/* 131072 * (64 + 8*832) = 840 MiB */
		return 65536U;			/* 65536 * (64 + 8*832) = 420 MiB */
	}

	{
		Size		budget = (Size) hnsw_dist_filter_cache_mb << 20;
		Size		per_bucket = sizeof(HnswDistFilterBucketTags) +
			HNSW_DIST_FILTER_WAYS * sizeof(HnswDistFilterSlot);

		buckets = 64U;
		while ((Size) (buckets * 2U) * per_bucket <= budget && buckets < (1U << 20))
			buckets *= 2U;
		if ((Size) buckets * per_bucket > budget)
			return 0;
	}
	return buckets;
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
	sz = add_size(sz, mul_size((Size) buckets * HNSW_DIST_FILTER_WAYS, sizeof(HnswDistFilterSlot)));
	sz = add_size(sz, mul_size((Size) HNSW_DIST_FILTER_BLKGEN_BUCKETS, sizeof(pg_atomic_uint64)));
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
	hnsw_dist_filter_cpu_ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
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
		hnsw_dist_filter_slots = NULL;
		hnsw_dist_filter_blk_gen = NULL;
		hnsw_dist_filter_bucket_mask = 0;
		return;
	}

	base = (char *) ShmemInitStruct("hnsw dist filter cache", sz, &found);
	base = (char *) (((uintptr_t) base + 63U) & ~(uintptr_t) 63U);
	hnsw_dist_filter_tags = (HnswDistFilterBucketTags *) base;
	hnsw_dist_filter_slots = (HnswDistFilterSlot *) (base + (Size) buckets * sizeof(HnswDistFilterBucketTags));
	hnsw_dist_filter_blk_gen = (pg_atomic_uint64 *) (
		(char *) hnsw_dist_filter_slots +
		(Size) buckets * HNSW_DIST_FILTER_WAYS * sizeof(HnswDistFilterSlot));
	hnsw_dist_filter_bucket_mask = buckets - 1U;

	if (!found)
	{
		memset(hnsw_dist_filter_tags, 0, (Size) buckets * sizeof(HnswDistFilterBucketTags));
		memset(hnsw_dist_filter_slots, 0, (Size) buckets * HNSW_DIST_FILTER_WAYS * sizeof(HnswDistFilterSlot));
		memset(hnsw_dist_filter_blk_gen, 0, (Size) HNSW_DIST_FILTER_BLKGEN_BUCKETS * sizeof(pg_atomic_uint64));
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
						   bool is_l2, const Vector *queryVec)
{
	int			dim;
	int			nchunks;
	int			padded;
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
		hnsw_dist_filter_tags == NULL || hnsw_dist_filter_slots == NULL ||
		queryVec == NULL)
		return;

	dim = queryVec->dim;
	if (dim < HNSW_DIST_FILTER_MIN_DIM || dim > HNSW_DIST_FILTER_MAX_DIM)
		return;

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
	if (unlikely(norm2 <= 1e-20f))
		return;

	nchunks = (dim + 127) >> 7;
	padded = nchunks << 7;
	HnswDistFilterRotateVecAvx2(dim, queryVec->x, q_rot, nchunks);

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

	sq->dim = (uint16) dim;
	sq->nchunks = (uint16) nchunks;
	sq->nchunks1 = (uint16) ((nchunks + 1) >> 1);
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

static pg_noinline HNSW_DIST_FILTER_TARGET_AVX2 void
HnswDistFilterInsertAvx2(const HnswDistFilterQuery *sq,
					 BlockNumber blkno, OffsetNumber offno,
					 void *entry_ptr, uint64 opt_ver,
					 const float *x_vec)
{
	uint64		h;
	uint32		b1;
	uint32		b2;
	uint64		tag;
	uint64		cur_gen;
	uint64	   *fp1;
	uint64	   *fp2;
	uint32		target_b = 0;
	int			victim = -1;
	int			free1 = 0;
	int			free2 = 0;
	int			first_empty1 = -1;
	int			first_empty2 = -1;
	int			dim;
	int			nchunks;
	int			nchunks1;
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
	float		c;
	float		c_hi;
	float		c_b3;
	HnswDistFilterSlot *slot;
	uint64		seq;
	uint8		b3_local[HNSW_DIST_FILTER_BIT_BYTES];
	uint8		b2_local[HNSW_DIST_FILTER_BIT_BYTES];
	uint8		lo_local[HNSW_DIST_FILTER_STAGE_BYTES];
	__m256		vnorm = _mm256_setzero_ps();
	float		tmpf[8];
	int			i;
	int			g;

	if (unlikely(!sq->active || hnsw_dist_filter_tags == NULL ||
				 hnsw_dist_filter_slots == NULL || hnsw_dist_filter_blk_gen == NULL ||
				 entry_ptr == NULL))
		return;

	cur_gen = HnswDistFilterReadBlkGen(sq->rel_hash, blkno);
	if (unlikely((cur_gen & UINT64CONST(0xFFFF)) != 0))
		return;

	h = HnswDistFilterKeyHashFromTid48(sq->rel_hash, ((uint64) blkno << 16) | (uint64) offno);
	b1 = (uint32) h & hnsw_dist_filter_bucket_mask;
	b2 = (uint32) (h >> 32) & hnsw_dist_filter_bucket_mask;
	tag = HnswDistFilterTag64FromHash(h, 0);
	fp1 = hnsw_dist_filter_tags[b1].fp;
	fp2 = hnsw_dist_filter_tags[b2].fp;

	for (int w = 0; w < HNSW_DIST_FILTER_WAYS; w++)
	{
		if (fp1[w] == tag)
		{
			HnswDistFilterSlot *cand = &hnsw_dist_filter_slots[(b1 << 3) | (uint32) w];

			if (cand->dbOid == sq->dbOid && cand->relNode == sq->relNode &&
				cand->blkno == blkno && cand->offno == offno &&
				cand->dim == (uint16) sq->dim && cand->blk_gen == cur_gen)
				return;
			target_b = b1;
			victim = w;
			break;
		}
		if (fp1[w] == 0)
		{
			if (first_empty1 < 0)
				first_empty1 = w;
			free1++;
		}
	}
	if (victim < 0 && b2 != b1)
	{
		for (int w = 0; w < HNSW_DIST_FILTER_WAYS; w++)
		{
			if (fp2[w] == tag)
			{
				HnswDistFilterSlot *cand = &hnsw_dist_filter_slots[(b2 << 3) | (uint32) w];

				if (cand->dbOid == sq->dbOid && cand->relNode == sq->relNode &&
					cand->blkno == blkno && cand->offno == offno &&
					cand->dim == (uint16) sq->dim && cand->blk_gen == cur_gen)
					return;
				target_b = b2;
				victim = w;
				break;
			}
			if (fp2[w] == 0)
			{
				if (first_empty2 < 0)
					first_empty2 = w;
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
		for (int w = 0; w < HNSW_DIST_FILTER_WAYS; w++)
		{
			HnswDistFilterSlot *cand = &hnsw_dist_filter_slots[(b1 << 3) | (uint32) w];

			if (cand->dbOid == sq->dbOid && cand->relNode == sq->relNode &&
				cand->blkno == blkno && cand->offno == offno)
			{
				target_b = b1;
				victim = w;
				break;
			}
		}
		if (victim < 0 && b2 != b1)
		{
			for (int w = 0; w < HNSW_DIST_FILTER_WAYS; w++)
			{
				HnswDistFilterSlot *cand = &hnsw_dist_filter_slots[(b2 << 3) | (uint32) w];

				if (cand->dbOid == sq->dbOid && cand->relNode == sq->relNode &&
					cand->blkno == blkno && cand->offno == offno)
				{
					target_b = b2;
					victim = w;
					break;
				}
			}
		}
		if (victim < 0)
			return;
	}

	dim = (int) sq->dim;
	for (i = 0; i + 8 <= dim; i += 8)
	{
		__m256		v = _mm256_loadu_ps(x_vec + i);

		_mm256_storeu_ps(x_copy + i, v);
		vnorm = _mm256_fmadd_ps(v, v, vnorm);
	}
	_mm256_storeu_ps(tmpf, vnorm);
	for (int k = 0; k < 8; k++)
		norm2 += tmpf[k];
	for (; i < dim; i++)
	{
		float		v = x_vec[i];

		x_copy[i] = v;
		norm2 += v * v;
	}
	if (unlikely(!calico_optimistic_validate(entry_ptr, opt_ver) ||
				 HnswDistFilterReadBlkGen(sq->rel_hash, blkno) != cur_gen))
		return;
	if (unlikely(norm2 <= 1e-20f))
		return;

	nchunks = (int) sq->nchunks;
	nchunks1 = (int) sq->nchunks1;
	padded = nchunks << 7;
	HnswDistFilterRotateVecAvx2(dim, x_copy, x_rot, nchunks);

	sigma = sqrtf(norm2 / (float) padded);
	inv_delta = 1.0f / (sigma * 0.3352f);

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
			__m256i		lp0 = _mm256_or_si256(
				_mm256_or_si256(_mm256_and_si256(u0, mask_03),
								_mm256_slli_epi16(_mm256_and_si256(u1, mask_03), 2)),
				_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(u2, mask_03), 4),
								_mm256_slli_epi16(_mm256_and_si256(u3, mask_03), 6)));
			__m256i		u4 = _mm256_setzero_si256();
			__m256i		u5 = _mm256_setzero_si256();
			__m256i		u6 = _mm256_setzero_si256();
			__m256i		u7 = _mm256_setzero_si256();
			__m256i		p3;
			__m256i		p2;

			_mm256_storeu_si256((__m256i *) (lo_local + (g << 5)), lp0);
			if (g + 1 < nchunks)
			{
				const float *p_hi = p + 128;
				__m256i		lp1;

				u4 = HnswDistFilterQuant32Avx2(p_hi + 0, vinvd, &vip, &vn2, &vip_hi, &vn2_hi, &vip_b3);
				u5 = HnswDistFilterQuant32Avx2(p_hi + 32, vinvd, &vip, &vn2, &vip_hi, &vn2_hi, &vip_b3);
				u6 = HnswDistFilterQuant32Avx2(p_hi + 64, vinvd, &vip, &vn2, &vip_hi, &vn2_hi, &vip_b3);
				u7 = HnswDistFilterQuant32Avx2(p_hi + 96, vinvd, &vip, &vn2, &vip_hi, &vn2_hi, &vip_b3);
				lp1 = _mm256_or_si256(
					_mm256_or_si256(_mm256_and_si256(u4, mask_03),
									_mm256_slli_epi16(_mm256_and_si256(u5, mask_03), 2)),
					_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(u6, mask_03), 4),
									_mm256_slli_epi16(_mm256_and_si256(u7, mask_03), 6)));
				_mm256_storeu_si256((__m256i *) (lo_local + ((g + 1) << 5)), lp1);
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

			p3 = PACK_BIT_PLANE(3);
			p2 = PACK_BIT_PLANE(2);
#undef PACK_BIT_PLANE
			_mm256_storeu_si256((__m256i *) (b3_local + ((g >> 1) << 5)), p3);
			_mm256_storeu_si256((__m256i *) (b2_local + ((g >> 1) << 5)), p2);
		}
		_mm256_storeu_ps(tmpf, vip);
		for (int k = 0; k < 8; k++)
			raw_ip += tmpf[k];
		_mm256_storeu_ps(tmpf, vn2);
		for (int k = 0; k < 8; k++)
			norm2_x2 += tmpf[k];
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

	if (unlikely(raw_ip <= 1e-12f || norm2_x2 <= 1.0f ||
				 raw_ip_hi <= 1e-12f || norm2_hi <= 1.0f ||
				 raw_ip_b3 <= 1e-12f))
		return;

	c = raw_ip / sqrtf(norm2 * norm2_x2);
	c_hi = raw_ip_hi / sqrtf(norm2 * norm2_hi);
	c_b3 = raw_ip_b3 / sqrtf(norm2 * (float) padded);
	if (unlikely(c <= 1e-6f || c >= 0.999999f ||
				 c_hi <= 1e-6f || c_hi >= 0.999999f ||
				 c_b3 <= 1e-6f || c_b3 >= 0.999999f))
		return;

	slot = &hnsw_dist_filter_slots[(target_b << 3) | (uint32) victim];
	seq = pg_atomic_read_u64(&slot->seq);
	if ((seq & 1ULL) != 0)
		return;
	if (!pg_atomic_compare_exchange_u64(&slot->seq, &seq, seq + 1ULL))
		return;

	slot->dbOid = sq->dbOid;
	slot->relNode = sq->relNode;
	slot->blkno = blkno;
	slot->offno = offno;
	slot->dim = sq->dim;
	slot->blk_gen = cur_gen;
	slot->half_norm2_x = 0.5f * norm2;
	slot->inv_norm2_x = 1.0f / norm2;
	slot->scale_x = norm2 / raw_ip;
	slot->err_coef_x = norm2 * (1.0f - c * c) / (c * c * (float) (padded - 1));
	slot->scale_hi = norm2 / raw_ip_hi;
	slot->err_coef_hi = norm2 * (1.0f - c_hi * c_hi) / (c_hi * c_hi * (float) (padded - 1));
	slot->scale_b3 = norm2 / raw_ip_b3;
	slot->err_coef_b3 = norm2 * (1.0f - c_b3 * c_b3) / (c_b3 * c_b3 * (float) (padded - 1));
	memcpy(slot->b3, b3_local, (Size) nchunks1 * 32);
	memcpy(slot->b2, b2_local, (Size) nchunks1 * 32);
	memcpy(slot->lo2, lo_local, (Size) nchunks * 32);

	pg_write_barrier();
	__atomic_store_n(&hnsw_dist_filter_tags[target_b].fp[victim], tag, __ATOMIC_RELEASE);
	pg_write_barrier();
	pg_atomic_write_u64(&slot->seq, seq + 2ULL);
}
#endif

void
HnswDistFilterPrepareQuery(HnswDistFilterQuery *sq,
					   Oid dbOid, RelFileNumber relNode,
					   bool is_l2, const Vector *queryVec)
{
#ifdef HNSW_DIST_FILTER_CAN_AVX2
	if (likely(hnsw_dist_filter_cpu_ok))
	{
		HnswDistFilterPrepareQueryAvx2(sq, dbOid, relNode, is_l2, queryVec);
		return;
	}
#endif
	sq->active = false;
}

void
HnswDistFilterInsert(const HnswDistFilterQuery *sq,
				 BlockNumber blkno, OffsetNumber offno,
				 void *entry_ptr, uint64 opt_ver,
				 const float *x_vec)
{
#ifdef HNSW_DIST_FILTER_CAN_AVX2
	if (likely(hnsw_dist_filter_cpu_ok))
	{
		HnswDistFilterInsertAvx2(sq, blkno, offno, entry_ptr, opt_ver, x_vec);
		return;
	}
#endif
}
