#ifndef VECTOR_SIMD_H
#define VECTOR_SIMD_H

#include "halfutils.h"
#include "halfvec.h"
#include "vector.h"

#if (defined(__GNUC__) || defined(__clang__)) && defined(__AVX__) && defined(__FMA__)
#define VECTOR_NATIVE_AVX_FMA 1
#endif

#if defined(VECTOR_NATIVE_AVX_FMA) || defined(USE_DISPATCH)
#include <immintrin.h>

#define VECTOR_REDUCE4_FMA_SUMS(ss0, ss1, ss2, ss3, d0_out, d1_out, d2_out, d3_out) \
	do { \
		__m256		_h01 = _mm256_hadd_ps((ss0), (ss1)); \
		__m256		_h23 = _mm256_hadd_ps((ss2), (ss3)); \
		__m256		_h = _mm256_hadd_ps(_h01, _h23); \
		__m128		_sum4 = _mm_add_ps(_mm256_castps256_ps128(_h), _mm256_extractf128_ps(_h, 1)); \
		float		_tmp4[4]; \
		_mm_storeu_ps(_tmp4, _sum4); \
		*(d0_out) = _tmp4[0]; \
		*(d1_out) = _tmp4[1]; \
		*(d2_out) = _tmp4[2]; \
		*(d3_out) = _tmp4[3]; \
	} while (0)

#define VECTOR_INNER_PRODUCT_X4_CORE(dim, ax, b0, b1, b2, b3, d0_out, d1_out, d2_out, d3_out, PREF_STMT) \
	do { \
		int			i = 0; \
		float		r0, r1, r2, r3; \
		__m256		s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps(); \
		__m256		s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps(); \
		__m256		s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps(); \
		__m256		s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps(); \
		for (; i + 16 <= (dim); i += 16) \
		{ \
			__m256		a0 = _mm256_loadu_ps((ax) + i); \
			__m256		a1 = _mm256_loadu_ps((ax) + i + 8); \
			s00 = _mm256_fmadd_ps(a0, _mm256_loadu_ps((b0) + i), s00); \
			s01 = _mm256_fmadd_ps(a1, _mm256_loadu_ps((b0) + i + 8), s01); \
			s10 = _mm256_fmadd_ps(a0, _mm256_loadu_ps((b1) + i), s10); \
			s11 = _mm256_fmadd_ps(a1, _mm256_loadu_ps((b1) + i + 8), s11); \
			s20 = _mm256_fmadd_ps(a0, _mm256_loadu_ps((b2) + i), s20); \
			s21 = _mm256_fmadd_ps(a1, _mm256_loadu_ps((b2) + i + 8), s21); \
			s30 = _mm256_fmadd_ps(a0, _mm256_loadu_ps((b3) + i), s30); \
			s31 = _mm256_fmadd_ps(a1, _mm256_loadu_ps((b3) + i + 8), s31); \
			PREF_STMT; \
		} \
		VECTOR_REDUCE4_FMA_SUMS(_mm256_add_ps(s00, s01), _mm256_add_ps(s10, s11), \
								_mm256_add_ps(s20, s21), _mm256_add_ps(s30, s31), \
								&r0, &r1, &r2, &r3); \
		for (; i < (dim); i++) \
		{ \
			float		av = (ax)[i]; \
			r0 += av * (b0)[i]; \
			r1 += av * (b1)[i]; \
			r2 += av * (b2)[i]; \
			r3 += av * (b3)[i]; \
		} \
		*(d0_out) = r0; \
		*(d1_out) = r1; \
		*(d2_out) = r2; \
		*(d3_out) = r3; \
	} while (0)

#define VECTOR_L2_SQUARED_X4_CORE(dim, ax, b0, b1, b2, b3, d0_out, d1_out, d2_out, d3_out, PREF_STMT) \
	do { \
		int			i = 0; \
		float		r0, r1, r2, r3; \
		__m256		s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps(); \
		__m256		s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps(); \
		__m256		s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps(); \
		__m256		s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps(); \
		for (; i + 16 <= (dim); i += 16) \
		{ \
			__m256		a0 = _mm256_loadu_ps((ax) + i); \
			__m256		a1 = _mm256_loadu_ps((ax) + i + 8); \
			__m256		t0 = _mm256_sub_ps(a0, _mm256_loadu_ps((b0) + i)); \
			__m256		t1 = _mm256_sub_ps(a1, _mm256_loadu_ps((b0) + i + 8)); \
			s00 = _mm256_fmadd_ps(t0, t0, s00); \
			s01 = _mm256_fmadd_ps(t1, t1, s01); \
			t0 = _mm256_sub_ps(a0, _mm256_loadu_ps((b1) + i)); \
			t1 = _mm256_sub_ps(a1, _mm256_loadu_ps((b1) + i + 8)); \
			s10 = _mm256_fmadd_ps(t0, t0, s10); \
			s11 = _mm256_fmadd_ps(t1, t1, s11); \
			t0 = _mm256_sub_ps(a0, _mm256_loadu_ps((b2) + i)); \
			t1 = _mm256_sub_ps(a1, _mm256_loadu_ps((b2) + i + 8)); \
			s20 = _mm256_fmadd_ps(t0, t0, s20); \
			s21 = _mm256_fmadd_ps(t1, t1, s21); \
			t0 = _mm256_sub_ps(a0, _mm256_loadu_ps((b3) + i)); \
			t1 = _mm256_sub_ps(a1, _mm256_loadu_ps((b3) + i + 8)); \
			s30 = _mm256_fmadd_ps(t0, t0, s30); \
			s31 = _mm256_fmadd_ps(t1, t1, s31); \
			PREF_STMT; \
		} \
		VECTOR_REDUCE4_FMA_SUMS(_mm256_add_ps(s00, s01), _mm256_add_ps(s10, s11), \
								_mm256_add_ps(s20, s21), _mm256_add_ps(s30, s31), \
								&r0, &r1, &r2, &r3); \
		for (; i < (dim); i++) \
		{ \
			float		av = (ax)[i]; \
			float		d0 = av - (b0)[i]; \
			float		d1 = av - (b1)[i]; \
			float		d2 = av - (b2)[i]; \
			float		d3 = av - (b3)[i]; \
			r0 += d0 * d0; \
			r1 += d1 * d1; \
			r2 += d2 * d2; \
			r3 += d3 * d3; \
		} \
		*(d0_out) = r0; \
		*(d1_out) = r1; \
		*(d2_out) = r2; \
		*(d3_out) = r3; \
	} while (0)

#define VECTOR_INNER_PRODUCT_X2_CORE(dim, ax, b0, b1, d0_out, d1_out, PREF_STMT) \
	do { \
		int			i = 0; \
		float		r0, r1; \
		__m256		s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps(); \
		__m256		s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps(); \
		__m256		_sum0, _sum1, _h01; \
		__m128		_s4; \
		float		_tmp2[4]; \
		for (; i + 16 <= (dim); i += 16) \
		{ \
			__m256		a0 = _mm256_loadu_ps((ax) + i); \
			__m256		a1 = _mm256_loadu_ps((ax) + i + 8); \
			s00 = _mm256_fmadd_ps(a0, _mm256_loadu_ps((b0) + i), s00); \
			s01 = _mm256_fmadd_ps(a1, _mm256_loadu_ps((b0) + i + 8), s01); \
			s10 = _mm256_fmadd_ps(a0, _mm256_loadu_ps((b1) + i), s10); \
			s11 = _mm256_fmadd_ps(a1, _mm256_loadu_ps((b1) + i + 8), s11); \
			PREF_STMT; \
		} \
		_sum0 = _mm256_add_ps(s00, s01); \
		_sum1 = _mm256_add_ps(s10, s11); \
		_h01 = _mm256_hadd_ps(_sum0, _sum1); \
		_h01 = _mm256_hadd_ps(_h01, _h01); \
		_s4 = _mm_add_ps(_mm256_castps256_ps128(_h01), _mm256_extractf128_ps(_h01, 1)); \
		_mm_storeu_ps(_tmp2, _s4); \
		r0 = _tmp2[0]; \
		r1 = _tmp2[1]; \
		for (; i < (dim); i++) \
		{ \
			float		av = (ax)[i]; \
			r0 += av * (b0)[i]; \
			r1 += av * (b1)[i]; \
		} \
		*(d0_out) = r0; \
		*(d1_out) = r1; \
	} while (0)

#define VECTOR_L2_SQUARED_X2_CORE(dim, ax, b0, b1, d0_out, d1_out, PREF_STMT) \
	do { \
		int			i = 0; \
		float		r0, r1; \
		__m256		s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps(); \
		__m256		s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps(); \
		__m256		_sum0, _sum1, _h01; \
		__m128		_s4; \
		float		_tmp2[4]; \
		for (; i + 16 <= (dim); i += 16) \
		{ \
			__m256		a0 = _mm256_loadu_ps((ax) + i); \
			__m256		a1 = _mm256_loadu_ps((ax) + i + 8); \
			__m256		t0 = _mm256_sub_ps(a0, _mm256_loadu_ps((b0) + i)); \
			__m256		t1 = _mm256_sub_ps(a1, _mm256_loadu_ps((b0) + i + 8)); \
			s00 = _mm256_fmadd_ps(t0, t0, s00); \
			s01 = _mm256_fmadd_ps(t1, t1, s01); \
			t0 = _mm256_sub_ps(a0, _mm256_loadu_ps((b1) + i)); \
			t1 = _mm256_sub_ps(a1, _mm256_loadu_ps((b1) + i + 8)); \
			s10 = _mm256_fmadd_ps(t0, t0, s10); \
			s11 = _mm256_fmadd_ps(t1, t1, s11); \
			PREF_STMT; \
		} \
		_sum0 = _mm256_add_ps(s00, s01); \
		_sum1 = _mm256_add_ps(s10, s11); \
		_h01 = _mm256_hadd_ps(_sum0, _sum1); \
		_h01 = _mm256_hadd_ps(_h01, _h01); \
		_s4 = _mm_add_ps(_mm256_castps256_ps128(_h01), _mm256_extractf128_ps(_h01, 1)); \
		_mm_storeu_ps(_tmp2, _s4); \
		r0 = _tmp2[0]; \
		r1 = _tmp2[1]; \
		for (; i < (dim); i++) \
		{ \
			float		av = (ax)[i]; \
			float		d0 = av - (b0)[i]; \
			float		d1 = av - (b1)[i]; \
			r0 += d0 * d0; \
			r1 += d1 * d1; \
		} \
		*(d0_out) = r0; \
		*(d1_out) = r1; \
	} while (0)
#endif

#if !defined(VECTOR_NATIVE_AVX_FMA) && defined(USE_DISPATCH)
extern float (*VectorL2SquaredDistancePtr) (int dim, const float *ax, const float *bx);
extern float (*VectorInnerProductPtr) (int dim, const float *ax, const float *bx);
extern double (*VectorCosineSimilarityPtr) (int dim, const float *ax, const float *bx);
extern bool vector_has_avx_fma;
#endif

extern void VectorInit(void);

#define VECTOR_L2_SQUARED_AVX_FMA_CORE(dim, ax, bx, PREFETCH_STMT) \
	do { \
		int			i = 0; \
		float		distance; \
		__m256		sum0 = _mm256_setzero_ps(); \
		__m256		sum1 = _mm256_setzero_ps(); \
		__m256		sum2 = _mm256_setzero_ps(); \
		__m256		sum3 = _mm256_setzero_ps(); \
		__m128		hi; \
		__m128		lo; \
		for (; i + 32 <= (dim); i += 32) \
		{ \
			__m256		d0 = _mm256_sub_ps(_mm256_loadu_ps((ax) + i), _mm256_loadu_ps((bx) + i)); \
			__m256		d1 = _mm256_sub_ps(_mm256_loadu_ps((ax) + i + 8), _mm256_loadu_ps((bx) + i + 8)); \
			__m256		d2 = _mm256_sub_ps(_mm256_loadu_ps((ax) + i + 16), _mm256_loadu_ps((bx) + i + 16)); \
			__m256		d3 = _mm256_sub_ps(_mm256_loadu_ps((ax) + i + 24), _mm256_loadu_ps((bx) + i + 24)); \
			sum0 = _mm256_fmadd_ps(d0, d0, sum0); \
			sum1 = _mm256_fmadd_ps(d1, d1, sum1); \
			sum2 = _mm256_fmadd_ps(d2, d2, sum2); \
			sum3 = _mm256_fmadd_ps(d3, d3, sum3); \
			PREFETCH_STMT; \
		} \
		for (; i + 8 <= (dim); i += 8) \
		{ \
			__m256		d = _mm256_sub_ps(_mm256_loadu_ps((ax) + i), _mm256_loadu_ps((bx) + i)); \
			sum0 = _mm256_fmadd_ps(d, d, sum0); \
		} \
		sum0 = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3)); \
		hi = _mm256_extractf128_ps(sum0, 1); \
		lo = _mm256_castps256_ps128(sum0); \
		lo = _mm_add_ps(lo, hi); \
		hi = _mm_movehl_ps(lo, lo); \
		lo = _mm_add_ps(lo, hi); \
		lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55)); \
		distance = _mm_cvtss_f32(lo); \
		for (; i < (dim); i++) \
		{ \
			float		diff = (ax)[i] - (bx)[i]; \
			distance += diff * diff; \
		} \
		return distance; \
	} while (0)

#define VECTOR_L2_SQUARED_AVX_FMA_IMPL(dim, ax, bx) \
	VECTOR_L2_SQUARED_AVX_FMA_CORE(dim, ax, bx, \
		do { \
			if ((i & 32) == 0 && i + 128 < (dim)) \
				__builtin_prefetch((bx) + i + 128, 0, 2); \
		} while (0))

#define VECTOR_L2_SQUARED_AVX_FMA_PREFETCH_IMPL(dim, ax, bx, pref_bx) \
	VECTOR_L2_SQUARED_AVX_FMA_CORE(dim, ax, bx, \
		do { \
			__builtin_prefetch((pref_bx) + i + 15, 0, 3); \
			__builtin_prefetch((pref_bx) + i + 31, 0, 3); \
		} while (0))

#define VECTOR_INNER_PRODUCT_AVX_FMA_CORE(dim, ax, bx, PREFETCH_STMT) \
	do { \
		int			i = 0; \
		float		distance; \
		__m256		sum0 = _mm256_setzero_ps(); \
		__m256		sum1 = _mm256_setzero_ps(); \
		__m256		sum2 = _mm256_setzero_ps(); \
		__m256		sum3 = _mm256_setzero_ps(); \
		__m128		hi; \
		__m128		lo; \
		for (; i + 32 <= (dim); i += 32) \
		{ \
			sum0 = _mm256_fmadd_ps(_mm256_loadu_ps((ax) + i), _mm256_loadu_ps((bx) + i), sum0); \
			sum1 = _mm256_fmadd_ps(_mm256_loadu_ps((ax) + i + 8), _mm256_loadu_ps((bx) + i + 8), sum1); \
			sum2 = _mm256_fmadd_ps(_mm256_loadu_ps((ax) + i + 16), _mm256_loadu_ps((bx) + i + 16), sum2); \
			sum3 = _mm256_fmadd_ps(_mm256_loadu_ps((ax) + i + 24), _mm256_loadu_ps((bx) + i + 24), sum3); \
			PREFETCH_STMT; \
		} \
		for (; i + 8 <= (dim); i += 8) \
			sum0 = _mm256_fmadd_ps(_mm256_loadu_ps((ax) + i), _mm256_loadu_ps((bx) + i), sum0); \
		sum0 = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3)); \
		hi = _mm256_extractf128_ps(sum0, 1); \
		lo = _mm256_castps256_ps128(sum0); \
		lo = _mm_add_ps(lo, hi); \
		hi = _mm_movehl_ps(lo, lo); \
		lo = _mm_add_ps(lo, hi); \
		lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55)); \
		distance = _mm_cvtss_f32(lo); \
		for (; i < (dim); i++) \
			distance += (ax)[i] * (bx)[i]; \
		return distance; \
	} while (0)

#define VECTOR_INNER_PRODUCT_AVX_FMA_IMPL(dim, ax, bx) \
	VECTOR_INNER_PRODUCT_AVX_FMA_CORE(dim, ax, bx, \
		do { \
			if ((i & 32) == 0 && i + 128 < (dim)) \
				__builtin_prefetch((bx) + i + 128, 0, 2); \
		} while (0))

#define VECTOR_INNER_PRODUCT_AVX_FMA_PREFETCH_IMPL(dim, ax, bx, pref_bx) \
	VECTOR_INNER_PRODUCT_AVX_FMA_CORE(dim, ax, bx, \
		do { \
			__builtin_prefetch((pref_bx) + i + 15, 0, 3); \
			__builtin_prefetch((pref_bx) + i + 31, 0, 3); \
		} while (0))

#define VECTOR_COSINE_AVX_FMA_IMPL(dim, ax, bx) \
	do { \
		int			i = 0; \
		float		similarity; \
		float		norma; \
		float		normb; \
		__m256		sim0 = _mm256_setzero_ps(); \
		__m256		sim1 = _mm256_setzero_ps(); \
		__m256		na0 = _mm256_setzero_ps(); \
		__m256		na1 = _mm256_setzero_ps(); \
		__m256		nb0 = _mm256_setzero_ps(); \
		__m256		nb1 = _mm256_setzero_ps(); \
		__m128		lo; \
		__m128		hi; \
		for (; i + 16 <= (dim); i += 16) \
		{ \
			__m256		a0 = _mm256_loadu_ps((ax) + i); \
			__m256		b0 = _mm256_loadu_ps((bx) + i); \
			__m256		a1 = _mm256_loadu_ps((ax) + i + 8); \
			__m256		b1 = _mm256_loadu_ps((bx) + i + 8); \
			sim0 = _mm256_fmadd_ps(a0, b0, sim0); \
			sim1 = _mm256_fmadd_ps(a1, b1, sim1); \
			na0 = _mm256_fmadd_ps(a0, a0, na0); \
			na1 = _mm256_fmadd_ps(a1, a1, na1); \
			nb0 = _mm256_fmadd_ps(b0, b0, nb0); \
			nb1 = _mm256_fmadd_ps(b1, b1, nb1); \
		} \
		for (; i + 8 <= (dim); i += 8) \
		{ \
			__m256		a0 = _mm256_loadu_ps((ax) + i); \
			__m256		b0 = _mm256_loadu_ps((bx) + i); \
			sim0 = _mm256_fmadd_ps(a0, b0, sim0); \
			na0 = _mm256_fmadd_ps(a0, a0, na0); \
			nb0 = _mm256_fmadd_ps(b0, b0, nb0); \
		} \
		sim0 = _mm256_add_ps(sim0, sim1); \
		na0 = _mm256_add_ps(na0, na1); \
		nb0 = _mm256_add_ps(nb0, nb1); \
		hi = _mm256_extractf128_ps(sim0, 1); lo = _mm256_castps256_ps128(sim0); lo = _mm_add_ps(lo, hi); hi = _mm_movehl_ps(lo, lo); lo = _mm_add_ps(lo, hi); lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55)); similarity = _mm_cvtss_f32(lo); \
		hi = _mm256_extractf128_ps(na0, 1); lo = _mm256_castps256_ps128(na0); lo = _mm_add_ps(lo, hi); hi = _mm_movehl_ps(lo, lo); lo = _mm_add_ps(lo, hi); lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55)); norma = _mm_cvtss_f32(lo); \
		hi = _mm256_extractf128_ps(nb0, 1); lo = _mm256_castps256_ps128(nb0); lo = _mm_add_ps(lo, hi); hi = _mm_movehl_ps(lo, lo); lo = _mm_add_ps(lo, hi); lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55)); normb = _mm_cvtss_f32(lo); \
		for (; i < (dim); i++) \
		{ \
			similarity += (ax)[i] * (bx)[i]; \
			norma += (ax)[i] * (ax)[i]; \
			normb += (bx)[i] * (bx)[i]; \
		} \
		return (double) similarity / sqrt((double) norma * (double) normb); \
	} while (0)

#if !defined(VECTOR_NATIVE_AVX_FMA) && defined(USE_DISPATCH)
#ifdef _MSC_VER
#define VECTOR_TARGET_AVX_FMA
#else
#define VECTOR_TARGET_AVX_FMA __attribute__((target("avx,fma")))
#endif

VECTOR_TARGET_AVX_FMA static inline float
VectorL2SquaredDistanceAvxFmaInline(int dim, const float *ax, const float *bx)
{
	VECTOR_L2_SQUARED_AVX_FMA_IMPL(dim, ax, bx);
}

VECTOR_TARGET_AVX_FMA static inline float
VectorInnerProductAvxFmaInline(int dim, const float *ax, const float *bx)
{
	VECTOR_INNER_PRODUCT_AVX_FMA_IMPL(dim, ax, bx);
}

VECTOR_TARGET_AVX_FMA static inline float
VectorL2SquaredDistanceAvxFmaPrefetchInline(int dim, const float *ax, const float *bx, const float *pref_bx)
{
	VECTOR_L2_SQUARED_AVX_FMA_PREFETCH_IMPL(dim, ax, bx, pref_bx);
}

VECTOR_TARGET_AVX_FMA static inline float
VectorInnerProductAvxFmaPrefetchInline(int dim, const float *ax, const float *bx, const float *pref_bx)
{
	VECTOR_INNER_PRODUCT_AVX_FMA_PREFETCH_IMPL(dim, ax, bx, pref_bx);
}
#define VECTOR_SIMD_X4_ATTR VECTOR_TARGET_AVX_FMA
#elif defined(VECTOR_NATIVE_AVX_FMA)
static inline float
VectorL2SquaredDistanceAvxFmaPrefetchInline(int dim, const float *ax, const float *bx, const float *pref_bx)
{
	VECTOR_L2_SQUARED_AVX_FMA_PREFETCH_IMPL(dim, ax, bx, pref_bx);
}

static inline float
VectorInnerProductAvxFmaPrefetchInline(int dim, const float *ax, const float *bx, const float *pref_bx)
{
	VECTOR_INNER_PRODUCT_AVX_FMA_PREFETCH_IMPL(dim, ax, bx, pref_bx);
}
#define VECTOR_SIMD_X4_ATTR
#endif

#if defined(VECTOR_SIMD_X4_ATTR)
VECTOR_SIMD_X4_ATTR static inline void
VectorInnerProductX2AvxFmaInline(int dim, const float *ax,
								 const float *b0, const float *b1,
								 float *d0, float *d1)
{
	VECTOR_INNER_PRODUCT_X2_CORE(dim, ax, b0, b1, d0, d1,
		do {
			if ((i & 48) == 0 && i + 128 < dim)
			{
				__builtin_prefetch(b0 + i + 128, 0, 2);
				__builtin_prefetch(b1 + i + 128, 0, 2);
			}
		} while (0));
}

VECTOR_SIMD_X4_ATTR static inline void
VectorL2SquaredX2AvxFmaInline(int dim, const float *ax,
							   const float *b0, const float *b1,
							   float *d0, float *d1)
{
	VECTOR_L2_SQUARED_X2_CORE(dim, ax, b0, b1, d0, d1,
		do {
			if ((i & 48) == 0 && i + 128 < dim)
			{
				__builtin_prefetch(b0 + i + 128, 0, 2);
				__builtin_prefetch(b1 + i + 128, 0, 2);
			}
		} while (0));
}

VECTOR_SIMD_X4_ATTR static inline void
VectorInnerProductX4AvxFmaInline(int dim, const float *ax,
								 const float *b0, const float *b1,
								 const float *b2, const float *b3,
								 float *d0, float *d1, float *d2, float *d3)
{
	VECTOR_INNER_PRODUCT_X4_CORE(dim, ax, b0, b1, b2, b3, d0, d1, d2, d3,
		do {
			if ((i & 48) == 0 && i + 128 < dim)
			{
				__builtin_prefetch(b0 + i + 128, 0, 2);
				__builtin_prefetch(b1 + i + 128, 0, 2);
				__builtin_prefetch(b2 + i + 128, 0, 2);
				__builtin_prefetch(b3 + i + 128, 0, 2);
			}
		} while (0));
}

VECTOR_SIMD_X4_ATTR static inline void
VectorInnerProductX4AvxFmaPrefetchInline(int dim, const float *ax,
										 const float *b0, const float *b1,
										 const float *b2, const float *b3,
										 const float *nb0, const float *nb1,
										 const float *nb2, const float *nb3,
										 float *d0, float *d1, float *d2, float *d3)
{
	VECTOR_INNER_PRODUCT_X4_CORE(dim, ax, b0, b1, b2, b3, d0, d1, d2, d3,
		do {
			if ((i & 48) == 0)
			{
				__builtin_prefetch(nb0 + i, 0, 2);
				__builtin_prefetch(nb1 + i, 0, 2);
				__builtin_prefetch(nb2 + i, 0, 2);
				__builtin_prefetch(nb3 + i, 0, 2);
			}
		} while (0));
}

VECTOR_SIMD_X4_ATTR static inline void
VectorL2SquaredX4AvxFmaInline(int dim, const float *ax,
							   const float *b0, const float *b1,
							   const float *b2, const float *b3,
							   float *d0, float *d1, float *d2, float *d3)
{
	VECTOR_L2_SQUARED_X4_CORE(dim, ax, b0, b1, b2, b3, d0, d1, d2, d3,
		do {
			if ((i & 48) == 0 && i + 128 < dim)
			{
				__builtin_prefetch(b0 + i + 128, 0, 2);
				__builtin_prefetch(b1 + i + 128, 0, 2);
				__builtin_prefetch(b2 + i + 128, 0, 2);
				__builtin_prefetch(b3 + i + 128, 0, 2);
			}
		} while (0));
}

VECTOR_SIMD_X4_ATTR static inline void
VectorL2SquaredX4AvxFmaPrefetchInline(int dim, const float *ax,
									   const float *b0, const float *b1,
									   const float *b2, const float *b3,
									   const float *nb0, const float *nb1,
									   const float *nb2, const float *nb3,
									   float *d0, float *d1, float *d2, float *d3)
{
	VECTOR_L2_SQUARED_X4_CORE(dim, ax, b0, b1, b2, b3, d0, d1, d2, d3,
		do {
			if ((i & 48) == 0)
			{
				__builtin_prefetch(nb0 + i, 0, 2);
				__builtin_prefetch(nb1 + i, 0, 2);
				__builtin_prefetch(nb2 + i, 0, 2);
				__builtin_prefetch(nb3 + i, 0, 2);
			}
		} while (0));
}
#undef VECTOR_SIMD_X4_ATTR
#endif

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#define HALFVEC_TARGET_F16C_FMA __attribute__((target("avx,f16c,fma")))

HALFVEC_TARGET_F16C_FMA static inline float
HalfvecL2SquaredDistanceF16cInline(int dim, const half *ax, const half *bx, const half *pref_bx)
{
	int			i = 0;
	float		distance;
	__m256		sum0 = _mm256_setzero_ps();
	__m256		sum1 = _mm256_setzero_ps();
	__m256		sum2 = _mm256_setzero_ps();
	__m256		sum3 = _mm256_setzero_ps();
	__m128		hi;
	__m128		lo;

	for (; i + 32 <= dim; i += 32)
	{
		__m256		d0 = _mm256_sub_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i))),
									   _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (bx + i))));
		__m256		d1 = _mm256_sub_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i + 8))),
									   _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (bx + i + 8))));
		__m256		d2 = _mm256_sub_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i + 16))),
									   _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (bx + i + 16))));
		__m256		d3 = _mm256_sub_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i + 24))),
									   _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (bx + i + 24))));

		sum0 = _mm256_fmadd_ps(d0, d0, sum0);
		sum1 = _mm256_fmadd_ps(d1, d1, sum1);
		sum2 = _mm256_fmadd_ps(d2, d2, sum2);
		sum3 = _mm256_fmadd_ps(d3, d3, sum3);
		if (pref_bx != NULL)
			__builtin_prefetch(pref_bx + i + 31, 0, 3);
		else if ((i & 64) == 0 && i + 256 < dim)
			__builtin_prefetch(bx + i + 256, 0, 2);
	}
	for (; i + 8 <= dim; i += 8)
	{
		__m256		d = _mm256_sub_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i))),
									  _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (bx + i))));

		sum0 = _mm256_fmadd_ps(d, d, sum0);
	}
	sum0 = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
	hi = _mm256_extractf128_ps(sum0, 1);
	lo = _mm256_castps256_ps128(sum0);
	lo = _mm_add_ps(lo, hi);
	hi = _mm_movehl_ps(lo, lo);
	lo = _mm_add_ps(lo, hi);
	lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55));
	distance = _mm_cvtss_f32(lo);
	for (; i < dim; i++)
	{
		float		diff = HalfToFloat4(ax[i]) - HalfToFloat4(bx[i]);

		distance += diff * diff;
	}
	return distance;
}

HALFVEC_TARGET_F16C_FMA static inline float
HalfvecInnerProductF16cInline(int dim, const half *ax, const half *bx, const half *pref_bx)
{
	int			i = 0;
	float		distance;
	__m256		sum0 = _mm256_setzero_ps();
	__m256		sum1 = _mm256_setzero_ps();
	__m256		sum2 = _mm256_setzero_ps();
	__m256		sum3 = _mm256_setzero_ps();
	__m128		hi;
	__m128		lo;

	for (; i + 32 <= dim; i += 32)
	{
		sum0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i))),
							   _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (bx + i))), sum0);
		sum1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i + 8))),
							   _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (bx + i + 8))), sum1);
		sum2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i + 16))),
							   _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (bx + i + 16))), sum2);
		sum3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i + 24))),
							   _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (bx + i + 24))), sum3);
		if (pref_bx != NULL)
			__builtin_prefetch(pref_bx + i + 31, 0, 3);
		else if ((i & 64) == 0 && i + 256 < dim)
			__builtin_prefetch(bx + i + 256, 0, 2);
	}
	for (; i + 8 <= dim; i += 8)
		sum0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i))),
							   _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (bx + i))), sum0);
	sum0 = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
	hi = _mm256_extractf128_ps(sum0, 1);
	lo = _mm256_castps256_ps128(sum0);
	lo = _mm_add_ps(lo, hi);
	hi = _mm_movehl_ps(lo, lo);
	lo = _mm_add_ps(lo, hi);
	lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55));
	distance = _mm_cvtss_f32(lo);
	for (; i < dim; i++)
		distance += HalfToFloat4(ax[i]) * HalfToFloat4(bx[i]);
	return distance;
}

HALFVEC_TARGET_F16C_FMA static inline void
HalfvecInnerProductX2F16cInline(int dim, const half *ax,
								const half *b0, const half *b1,
								float *d0_out, float *d1_out)
{
	int			i = 0;
	float		r0, r1;
	__m256		s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
	__m256		s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps();
	__m256		_sum0, _sum1, _h01;
	__m128		_s4;
	float		_tmp2[4];

	for (; i + 16 <= dim; i += 16)
	{
		__m256		a0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i)));
		__m256		a1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i + 8)));

		s00 = _mm256_fmadd_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b0 + i))), s00);
		s01 = _mm256_fmadd_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b0 + i + 8))), s01);
		s10 = _mm256_fmadd_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b1 + i))), s10);
		s11 = _mm256_fmadd_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b1 + i + 8))), s11);
		if ((i & 96) == 0 && i + 256 < dim)
		{
			__builtin_prefetch(b0 + i + 256, 0, 2);
			__builtin_prefetch(b1 + i + 256, 0, 2);
		}
	}
	_sum0 = _mm256_add_ps(s00, s01);
	_sum1 = _mm256_add_ps(s10, s11);
	_h01 = _mm256_hadd_ps(_sum0, _sum1);
	_h01 = _mm256_hadd_ps(_h01, _h01);
	_s4 = _mm_add_ps(_mm256_castps256_ps128(_h01), _mm256_extractf128_ps(_h01, 1));
	_mm_storeu_ps(_tmp2, _s4);
	r0 = _tmp2[0];
	r1 = _tmp2[1];
	for (; i < dim; i++)
	{
		float		av = HalfToFloat4(ax[i]);

		r0 += av * HalfToFloat4(b0[i]);
		r1 += av * HalfToFloat4(b1[i]);
	}
	*d0_out = r0;
	*d1_out = r1;
}

HALFVEC_TARGET_F16C_FMA static inline void
HalfvecL2SquaredX2F16cInline(int dim, const half *ax,
							 const half *b0, const half *b1,
							 float *d0_out, float *d1_out)
{
	int			i = 0;
	float		r0, r1;
	__m256		s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
	__m256		s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps();
	__m256		_sum0, _sum1, _h01;
	__m128		_s4;
	float		_tmp2[4];

	for (; i + 16 <= dim; i += 16)
	{
		__m256		a0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i)));
		__m256		a1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i + 8)));
		__m256		t0 = _mm256_sub_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b0 + i))));
		__m256		t1 = _mm256_sub_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b0 + i + 8))));

		s00 = _mm256_fmadd_ps(t0, t0, s00);
		s01 = _mm256_fmadd_ps(t1, t1, s01);
		t0 = _mm256_sub_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b1 + i))));
		t1 = _mm256_sub_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b1 + i + 8))));
		s10 = _mm256_fmadd_ps(t0, t0, s10);
		s11 = _mm256_fmadd_ps(t1, t1, s11);
		if ((i & 96) == 0 && i + 256 < dim)
		{
			__builtin_prefetch(b0 + i + 256, 0, 2);
			__builtin_prefetch(b1 + i + 256, 0, 2);
		}
	}
	_sum0 = _mm256_add_ps(s00, s01);
	_sum1 = _mm256_add_ps(s10, s11);
	_h01 = _mm256_hadd_ps(_sum0, _sum1);
	_h01 = _mm256_hadd_ps(_h01, _h01);
	_s4 = _mm_add_ps(_mm256_castps256_ps128(_h01), _mm256_extractf128_ps(_h01, 1));
	_mm_storeu_ps(_tmp2, _s4);
	r0 = _tmp2[0];
	r1 = _tmp2[1];
	for (; i < dim; i++)
	{
		float		av = HalfToFloat4(ax[i]);
		float		d0 = av - HalfToFloat4(b0[i]);
		float		d1 = av - HalfToFloat4(b1[i]);

		r0 += d0 * d0;
		r1 += d1 * d1;
	}
	*d0_out = r0;
	*d1_out = r1;
}

HALFVEC_TARGET_F16C_FMA static inline void
HalfvecInnerProductX4F16cInline(int dim, const half *ax,
								const half *b0, const half *b1,
								const half *b2, const half *b3,
								const half *nb0, const half *nb1,
								const half *nb2, const half *nb3,
								bool have_next,
								float *d0_out, float *d1_out,
								float *d2_out, float *d3_out)
{
	int			i = 0;
	float		r0, r1, r2, r3;
	__m256		s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
	__m256		s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps();
	__m256		s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps();
	__m256		s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps();

	for (; i + 16 <= dim; i += 16)
	{
		__m256		a0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i)));
		__m256		a1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i + 8)));

		s00 = _mm256_fmadd_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b0 + i))), s00);
		s01 = _mm256_fmadd_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b0 + i + 8))), s01);
		s10 = _mm256_fmadd_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b1 + i))), s10);
		s11 = _mm256_fmadd_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b1 + i + 8))), s11);
		s20 = _mm256_fmadd_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b2 + i))), s20);
		s21 = _mm256_fmadd_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b2 + i + 8))), s21);
		s30 = _mm256_fmadd_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b3 + i))), s30);
		s31 = _mm256_fmadd_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b3 + i + 8))), s31);
		if ((i & 96) == 0)
		{
			if (have_next)
			{
				__builtin_prefetch(nb0 + i, 0, 2);
				__builtin_prefetch(nb1 + i, 0, 2);
				__builtin_prefetch(nb2 + i, 0, 2);
				__builtin_prefetch(nb3 + i, 0, 2);
			}
			else if (i + 256 < dim)
			{
				__builtin_prefetch(b0 + i + 256, 0, 2);
				__builtin_prefetch(b1 + i + 256, 0, 2);
				__builtin_prefetch(b2 + i + 256, 0, 2);
				__builtin_prefetch(b3 + i + 256, 0, 2);
			}
		}
	}
	VECTOR_REDUCE4_FMA_SUMS(_mm256_add_ps(s00, s01), _mm256_add_ps(s10, s11),
							_mm256_add_ps(s20, s21), _mm256_add_ps(s30, s31),
							&r0, &r1, &r2, &r3);
	for (; i < dim; i++)
	{
		float		av = HalfToFloat4(ax[i]);

		r0 += av * HalfToFloat4(b0[i]);
		r1 += av * HalfToFloat4(b1[i]);
		r2 += av * HalfToFloat4(b2[i]);
		r3 += av * HalfToFloat4(b3[i]);
	}
	*d0_out = r0;
	*d1_out = r1;
	*d2_out = r2;
	*d3_out = r3;
}

HALFVEC_TARGET_F16C_FMA static inline void
HalfvecL2SquaredX4F16cInline(int dim, const half *ax,
							 const half *b0, const half *b1,
							 const half *b2, const half *b3,
							 const half *nb0, const half *nb1,
							 const half *nb2, const half *nb3,
							 bool have_next,
							 float *d0_out, float *d1_out,
							 float *d2_out, float *d3_out)
{
	int			i = 0;
	float		r0, r1, r2, r3;
	__m256		s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
	__m256		s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps();
	__m256		s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps();
	__m256		s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps();

	for (; i + 16 <= dim; i += 16)
	{
		__m256		a0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i)));
		__m256		a1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ax + i + 8)));
		__m256		t0 = _mm256_sub_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b0 + i))));
		__m256		t1 = _mm256_sub_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b0 + i + 8))));

		s00 = _mm256_fmadd_ps(t0, t0, s00);
		s01 = _mm256_fmadd_ps(t1, t1, s01);
		t0 = _mm256_sub_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b1 + i))));
		t1 = _mm256_sub_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b1 + i + 8))));
		s10 = _mm256_fmadd_ps(t0, t0, s10);
		s11 = _mm256_fmadd_ps(t1, t1, s11);
		t0 = _mm256_sub_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b2 + i))));
		t1 = _mm256_sub_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b2 + i + 8))));
		s20 = _mm256_fmadd_ps(t0, t0, s20);
		s21 = _mm256_fmadd_ps(t1, t1, s21);
		t0 = _mm256_sub_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b3 + i))));
		t1 = _mm256_sub_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b3 + i + 8))));
		s30 = _mm256_fmadd_ps(t0, t0, s30);
		s31 = _mm256_fmadd_ps(t1, t1, s31);
		if ((i & 96) == 0)
		{
			if (have_next)
			{
				__builtin_prefetch(nb0 + i, 0, 2);
				__builtin_prefetch(nb1 + i, 0, 2);
				__builtin_prefetch(nb2 + i, 0, 2);
				__builtin_prefetch(nb3 + i, 0, 2);
			}
			else if (i + 256 < dim)
			{
				__builtin_prefetch(b0 + i + 256, 0, 2);
				__builtin_prefetch(b1 + i + 256, 0, 2);
				__builtin_prefetch(b2 + i + 256, 0, 2);
				__builtin_prefetch(b3 + i + 256, 0, 2);
			}
		}
	}
	VECTOR_REDUCE4_FMA_SUMS(_mm256_add_ps(s00, s01), _mm256_add_ps(s10, s11),
							_mm256_add_ps(s20, s21), _mm256_add_ps(s30, s31),
							&r0, &r1, &r2, &r3);
	for (; i < dim; i++)
	{
		float		av = HalfToFloat4(ax[i]);
		float		d0 = av - HalfToFloat4(b0[i]);
		float		d1 = av - HalfToFloat4(b1[i]);
		float		d2 = av - HalfToFloat4(b2[i]);
		float		d3 = av - HalfToFloat4(b3[i]);

		r0 += d0 * d0;
		r1 += d1 * d1;
		r2 += d2 * d2;
		r3 += d3 * d3;
	}
	*d0_out = r0;
	*d1_out = r1;
	*d2_out = r2;
	*d3_out = r3;
}
#endif

static inline float
VectorL2SquaredDistanceScalar(int dim, const float *ax, const float *bx)
{
	float		s0 = 0.0f;
	float		s1 = 0.0f;
	float		s2 = 0.0f;
	float		s3 = 0.0f;
	int			i = 0;

	/* Auto-vectorized with 4 independent accumulators to hide FMA latency */
	for (; i + 4 <= dim; i += 4)
	{
		float		d0 = ax[i] - bx[i];
		float		d1 = ax[i + 1] - bx[i + 1];
		float		d2 = ax[i + 2] - bx[i + 2];
		float		d3 = ax[i + 3] - bx[i + 3];

		s0 += d0 * d0;
		s1 += d1 * d1;
		s2 += d2 * d2;
		s3 += d3 * d3;
	}
	for (; i < dim; i++)
	{
		float		d = ax[i] - bx[i];

		s0 += d * d;
	}
	return (s0 + s1) + (s2 + s3);
}

static inline float
VectorL2SquaredDistance(int dim, const float *ax, const float *bx)
{
#ifdef VECTOR_NATIVE_AVX_FMA
	VECTOR_L2_SQUARED_AVX_FMA_IMPL(dim, ax, bx);
#elif defined(USE_DISPATCH)
	return VectorL2SquaredDistancePtr(dim, ax, bx);
#else
	return VectorL2SquaredDistanceScalar(dim, ax, bx);
#endif
}

static inline float
VectorInnerProduct(int dim, const float *ax, const float *bx)
{
#ifdef VECTOR_NATIVE_AVX_FMA
	VECTOR_INNER_PRODUCT_AVX_FMA_IMPL(dim, ax, bx);
#elif defined(USE_DISPATCH)
	return VectorInnerProductPtr(dim, ax, bx);
#else
	float		s0 = 0.0f;
	float		s1 = 0.0f;
	float		s2 = 0.0f;
	float		s3 = 0.0f;
	int			i = 0;

	for (; i + 4 <= dim; i += 4)
	{
		s0 += ax[i] * bx[i];
		s1 += ax[i + 1] * bx[i + 1];
		s2 += ax[i + 2] * bx[i + 2];
		s3 += ax[i + 3] * bx[i + 3];
	}
	for (; i < dim; i++)
		s0 += ax[i] * bx[i];

	return (s0 + s1) + (s2 + s3);
#endif
}

static inline double
VectorCosineSimilarity(int dim, const float *ax, const float *bx)
{
#ifdef VECTOR_NATIVE_AVX_FMA
	VECTOR_COSINE_AVX_FMA_IMPL(dim, ax, bx);
#elif defined(USE_DISPATCH)
	return VectorCosineSimilarityPtr(dim, ax, bx);
#else
	float		similarity = 0.0f;
	float		norma = 0.0f;
	float		normb = 0.0f;

	for (int i = 0; i < dim; i++)
	{
		similarity += ax[i] * bx[i];
		norma += ax[i] * ax[i];
		normb += bx[i] * bx[i];
	}

	return (double) similarity / sqrt((double) norma * (double) normb);
#endif
}

#endif
