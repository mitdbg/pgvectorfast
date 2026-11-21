/* Shared HNSW tuple scoring and neighbor I/O. */
#ifndef HNSWIO_H
#define HNSWIO_H

#include "hnswprefetch.h"
#include "hnswdistfilter.h"
#include "hnswvisited.h"
#include "utils/rel.h"
#include "vector_simd.h"

extern __attribute__((visibility("hidden"))) double
HnswGetDistance(Datum a, Datum b, HnswSupport *support);

extern __attribute__((visibility("hidden"))) pg_noinline void
HnswLoadElementImpl(BlockNumber blkno, OffsetNumber offno, double *distance, HnswQuery * q, Relation index, HnswSupport * support, bool loadVec, double *maxDistance, HnswElement * element);

extern __attribute__((visibility("hidden"))) pg_noinline bool
HnswLoadNeighborTidsAndHashSlow(BlockNumber neighborPage, OffsetNumber neighborOffno,
								uint8 level, uint8 version, Relation index,
								HnswSupport * support, int m, int lm, int lc,
								uint32 mask, const uint32 *slots32,
								const uint64 *slots64,
								uint64 *tids48, uint32 *buckets, int *n_tids_out);

extern __attribute__((visibility("hidden"))) pg_noinline bool
HnswLoadUnvisitedMissingOrPinSlow(Relation index, HnswSupport * support,
								  const BlockNumber *batch_blocknums, int count,
								  const HnswUnvisited * unvisited,
								  CalicoOptimisticSlot *slots_out,
								  Size tuple_prefetch_bytes,
								  CalicoAsyncBatch **batch_out_ptr);

extern __attribute__((visibility("hidden"))) pg_noinline void
HnswLoadUnvisitedRaw(BlockNumber neighborPage, OffsetNumber neighborOffno,
					 uint8 level, uint8 version,
					 HnswUnvisited * unvisited, int *unvisitedLength,
					 visited_hash * v, Relation index, HnswSupport * support,
					 int m, int lm, int lc,
					 CalicoOptimisticSlot *slots_out, Size tuple_prefetch_bytes,
					 Size min_valid_bytes, HnswElementTuple *etups_out,
					 uint16 *etup_limits_out, CalicoAsyncBatch **batch_out_ptr);

extern __attribute__((visibility("hidden"))) pg_noinline void
HnswLoadUnvisitedDistFiltered(BlockNumber neighborPage, OffsetNumber neighborOffno,
						  uint8 level, uint8 version,
						  HnswUnvisited * unvisited, int *unvisitedLength,
						  visited_hash * v, Relation index, HnswSupport * support,
						  int m, int lm, int lc,
						  CalicoOptimisticSlot *slots_out, Size tuple_prefetch_bytes,
						  Size min_valid_bytes, HnswElementTuple *etups_out,
						  uint16 *etup_limits_out, CalicoAsyncBatch **batch_out_ptr,
						  uint64 dist_filter_rel_hash, bool dist_filter_active,
						  uint64 *key_hashes_out);

/* Read a line pointer once and bound every speculative tuple access to this
 * frame. Validation can reject raced data; it cannot undo an invalid pointer
 * dereference that has already happened. */
static inline void *
HnswOptimisticItem(Page page, OffsetNumber offno, Size minimum)
{
    ItemIdData item;
    unsigned offset, length;
    if (offno < FirstOffsetNumber ||
        offno > (BLCKSZ - SizeOfPageHeaderData) / sizeof(ItemIdData))
        return NULL;
    item = *(volatile ItemIdData *) PageGetItemId(page, offno);
    offset = ItemIdGetOffset(&item);
    length = ItemIdGetLength(&item);
    if (!ItemIdIsNormal(&item) || offset < SizeOfPageHeaderData ||
        length < minimum || offset + length > BLCKSZ)
        return NULL;
    return page + offset;
}

/*
 * Calculate a supported vector distance optimistically - assumes 'a' is stable but 'b' may be modified
 * Directly computes distance without copying by validating varlena header first
 */
static pg_attribute_always_inline bool
HnswGetDistanceOptimisticPrefetchImpl(HnswSupport *support, const Vector *a_vec,
									   const Vector *b_ptr, Size vec_size,
									   bool use_avx_fma, const float *pref_bx,
									   double *distance_out)
{
	uint32		vl_len = __atomic_load_n((const uint32 *) &b_ptr->vl_len_, __ATOMIC_RELAXED);
	int16		b_dim = __atomic_load_n((const int16 *) &b_ptr->dim, __ATOMIC_RELAXED);

	if (unlikely(b_dim != a_vec->dim || b_dim <= 0 ||
				 (vl_len >> 2) != (uint32) vec_size || (vl_len & 0x03) != 0))
		return false;

	Assert(support->vectorDistance != HNSW_VECTOR_DISTANCE_NONE);
	if (unlikely(support->isHalfvec))
	{
		const half *ax = ((const HalfVector *) a_vec)->x;
		const half *bx = ((const HalfVector *) b_ptr)->x;
		const half *pref_hx = (const half *) pref_bx;

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
		if (use_avx_fma || hnsw_dist_filter_cpu_ok)
		{
			if (support->vectorDistance == HNSW_VECTOR_DISTANCE_L2)
				*distance_out = (double) HalfvecL2SquaredDistanceF16cInline(b_dim, ax, bx, pref_hx);
			else
				*distance_out = (double) -HalfvecInnerProductF16cInline(b_dim, ax, bx, pref_hx);
			return true;
		}
#endif
		if (support->vectorDistance == HNSW_VECTOR_DISTANCE_L2)
			*distance_out = (double) HalfvecL2SquaredDistance(b_dim, (half *) ax, (half *) bx);
		else
			*distance_out = (double) -HalfvecInnerProduct(b_dim, (half *) ax, (half *) bx);
		return true;
	}
#if !defined(VECTOR_NATIVE_AVX_FMA) && defined(USE_DISPATCH)
	if (use_avx_fma)
	{
		if (pref_bx != NULL)
		{
			if (support->vectorDistance == HNSW_VECTOR_DISTANCE_L2)
				*distance_out = (double) VectorL2SquaredDistanceAvxFmaPrefetchInline(b_dim, a_vec->x, b_ptr->x, pref_bx);
			else
				*distance_out = (double) -VectorInnerProductAvxFmaPrefetchInline(b_dim, a_vec->x, b_ptr->x, pref_bx);
		}
		else
		{
			if (support->vectorDistance == HNSW_VECTOR_DISTANCE_L2)
				*distance_out = (double) VectorL2SquaredDistanceAvxFmaInline(b_dim, a_vec->x, b_ptr->x);
			else
				*distance_out = (double) -VectorInnerProductAvxFmaInline(b_dim, a_vec->x, b_ptr->x);
		}
		return true;
	}
#elif defined(VECTOR_NATIVE_AVX_FMA)
	(void) use_avx_fma;
	if (pref_bx != NULL)
	{
		if (support->vectorDistance == HNSW_VECTOR_DISTANCE_L2)
			*distance_out = (double) VectorL2SquaredDistanceAvxFmaPrefetchInline(b_dim, a_vec->x, b_ptr->x, pref_bx);
		else
			*distance_out = (double) -VectorInnerProductAvxFmaPrefetchInline(b_dim, a_vec->x, b_ptr->x, pref_bx);
		return true;
	}
#else
	(void) use_avx_fma;
	(void) pref_bx;
#endif
	if (support->vectorDistance == HNSW_VECTOR_DISTANCE_L2)
		*distance_out = (double) VectorL2SquaredDistance(b_dim, a_vec->x, b_ptr->x);
	else
		*distance_out = (double) -VectorInnerProduct(b_dim, a_vec->x, b_ptr->x);
	return true;
}

static pg_attribute_always_inline bool
HnswGetDistanceOptimisticImpl(HnswSupport *support, const Vector *a_vec, const Vector *b_ptr, Size vec_size, bool use_avx_fma, double *distance_out)
{
	return HnswGetDistanceOptimisticPrefetchImpl(support, a_vec, b_ptr, vec_size,
												use_avx_fma, NULL, distance_out);
}

static pg_attribute_always_inline void
HnswEmitUnvisited(uint64 tid48, BlockNumber blkno, OffsetNumber offno,
				  HnswUnvisited *unvisited_out, int *ulen_inout,
				  bool collect_batch_meta, BlockNumber *batch_blocknums,
				  uint16 *linp_offs, bool collect_calico_prefetch,
				  HnswSupport *support, BlockNumber *prev_pref_blk,
				  uint64 dist_filter_rel_hash, bool dist_filter_active,
				  uint64 *key_hashes_out)
{
	int			ulen = *ulen_inout;

	ItemPointerSet(&unvisited_out[ulen].indextid, blkno, offno);

	if (dist_filter_active)
	{
		uint64		kh = HnswDistFilterKeyHashFromTid48(dist_filter_rel_hash, tid48);

		key_hashes_out[ulen] = kh;
		HnswDistFilterPrefetchTagsFromHash(kh);
	}
	else if (collect_batch_meta)
	{
		batch_blocknums[ulen] = blkno;
		linp_offs[ulen] = likely(offno >= FirstOffsetNumber &&
								 offno <= (BLCKSZ - SizeOfPageHeaderData) / sizeof(ItemIdData))
			? (uint16) (offsetof(PageHeaderData, pd_linp) + (offno - 1) * sizeof(ItemIdData))
			: 0;
		if (likely(collect_calico_prefetch && support != NULL) && blkno != *prev_pref_blk)
		{
			calico_optimistic_prefetch_block(&support->read_handle, blkno);
			*prev_pref_blk = blkno;
		}
	}

	*ulen_inout = ulen + 1;
}

static pg_attribute_always_inline bool
HnswCollectUnvisitedFromNeighborImpl(BlockNumber neighborPage, OffsetNumber neighborOffno,
									 uint8 level, uint8 version,
									 const CalicoOptimisticSlot *pre_slot,
									 HnswUnvisited *unvisited_out, int *unvisited_cnt_out,
									 visited_hash *v, Relation index, HnswSupport *support,
									 int m, int lm, int lc,
									 bool collect_batch_meta,
									 BlockNumber *batch_blocknums,
									 uint16 *linp_offs,
									 bool collect_calico_prefetch,
									 uint64 dist_filter_rel_hash,
									 bool dist_filter_active,
									 uint64 *key_hashes_out)
{
	uint64		tids48[HNSW_MAX_M * 2];
	uint32		buckets[HNSW_MAX_M * 2];
	int			n_tids = 0;
	int			ulen = 0;
	HnswFastVisited *fv = &v->tids;
	uint32	   *slots32;
	uint64	   *slots;
	uint32		mask;
	BlockNumber prev_pref_blk = InvalidBlockNumber;
	const bool	opt_active = (calico_enable_optimistic_reads &&
							  calico_is_active() && !RelationUsesLocalBuffers(index));

	*unvisited_cnt_out = 0;

	if (unlikely(fv->count + lm > fv->grow_at))
		hnsw_fast_visited_grow(fv, (uint32) lm);

	slots32 = fv->slots32;
	slots = fv->slots;
	mask = fv->mask;

	/*
	 * Fast optimistic neighbor load + single-pass TID hash & prefetch:
	 * read ntup->indextids directly into registers, prefetch visited slots,
	 * and validate translation entry before mutating fv->slots/fv->slots32.
	 */
	if (likely(opt_active && (pre_slot != NULL || support != NULL)))
	{
		uint64		opt_version;
		uint32		buf_id;
		void	   *entry_ptr;
		bool		have_frame;

		if (pre_slot != NULL)
		{
			have_frame = pre_slot->opt_valid && pre_slot->entry_ptr != NULL;
			opt_version = pre_slot->version;
			buf_id = pre_slot->frame_id;
			entry_ptr = (void *) pre_slot->entry_ptr;
		}
		else
		{
			have_frame = calico_optimistic_lookup_handle_frame(&support->read_handle,
															   neighborPage,
															   &opt_version,
															   &buf_id,
															   &entry_ptr);
		}

		if (likely(have_frame))
		{
			if (likely(level >= lc && m >= 0 && m <= HNSW_MAX_M &&
					   lm >= 0 && lm <= HNSW_MAX_M * 2))
			{
				Page		page = CalicoFramePage(buf_id);
				Size		start = (Size) (level - lc) * (Size) m;
				Size		req_size = offsetof(HnswNeighborTupleData, indextids) +
					sizeof(ItemPointerData) * (start + (Size) lm);
				HnswNeighborTuple ntup = HnswOptimisticItem(page, neighborOffno, req_size);

				if (likely(ntup != NULL &&
						   ntup->version == version &&
						   ntup->count == (level + 2) * m))
				{
					const ItemPointerData *src_tids = &ntup->indextids[start];
					int			cnt = 0;

					for (int i = 0; i < lm; i++)
					{
						ItemPointerData tid;
						uint64		tid48;
						uint32		pos;

						memcpy(&tid, &src_tids[i], sizeof(ItemPointerData));
						if (!ItemPointerIsValid(&tid))
							break;

						tid48 = ((uint64) BlockIdGetBlockNumber(&tid.ip_blkid) << 16) |
							(uint64) tid.ip_posid;
						pos = hnsw_hash_tid48(tid48) & mask;
						tids48[cnt] = tid48;
						buckets[cnt] = pos;
						__builtin_prefetch(slots32 != NULL ? (const void *) &slots32[pos] : (const void *) &slots[pos], 0, 3);
						cnt++;
					}

					if (likely(calico_optimistic_validate(entry_ptr, opt_version)))
					{
						n_tids = cnt;
						goto have_tids;
					}
				}
			}
			calico_optimistic_neighbor_fallbacks++;
		}
		else
			calico_optimistic_neighbor_fallbacks++;
	}

	if (!HnswLoadNeighborTidsAndHashSlow(neighborPage, neighborOffno, level, version,
										 index, support, m, lm, lc, mask, slots32, slots,
										 tids48, buckets, &n_tids))
		return false;

have_tids:
	{
		int			i = 0;

		if (likely(slots32 != NULL))
		{
			uint32		gen32 = fv->gen;

			for (; i < n_tids; i++)
			{
				uint64		tid48 = tids48[i];
				uint32		blkno = (uint32) (tid48 >> 16);
				uint32		offno = (uint32) (tid48 & 0xffffU);
				uint32		target32;
				uint32		pos = buckets[i];
				bool		found = false;

				if (unlikely(!hnsw_visited32_fits(blkno, offno)))
				{
					hnsw_fast_visited_promote_u64(fv);
					slots = fv->slots;
					break;
				}

				target32 = hnsw_visited32_pack(gen32, blkno, offno);

				for (;;)
				{
					uint32		cur = slots32[pos];

					if (cur == target32)
					{
						found = true;
						break;
					}
					if ((cur >> HNSW_VISITED32_GEN_SHIFT) != gen32)
					{
						slots32[pos] = target32;
						fv->count++;
						break;
					}
					pos = (pos + 1) & mask;
				}

				if (!found)
					HnswEmitUnvisited(tid48, blkno, (OffsetNumber) offno,
									  unvisited_out, &ulen,
									  collect_batch_meta, batch_blocknums,
									  linp_offs, collect_calico_prefetch,
									  support, &prev_pref_blk,
									  dist_filter_rel_hash, dist_filter_active,
									  key_hashes_out);
			}
		}

		if (unlikely(i < n_tids))
		{
			uint16		gen = fv->gen;
			uint64		gen_prefix = (uint64) gen << 48;

			for (; i < n_tids; i++)
			{
				uint64		tid48 = tids48[i];
				uint64		target = gen_prefix | tid48;
				uint32		pos = buckets[i];
				bool		found = false;

				for (;;)
				{
					uint64		cur = slots[pos];

					if (cur == target)
					{
						found = true;
						break;
					}
					if ((uint16) (cur >> 48) != gen)
					{
						slots[pos] = target;
						fv->count++;
						break;
					}
					pos = (pos + 1) & mask;
				}

				if (!found)
				{
					BlockNumber blkno = (BlockNumber) (tid48 >> 16);
					OffsetNumber offno = (OffsetNumber) (tid48 & 0xffffU);

					HnswEmitUnvisited(tid48, blkno, offno,
									  unvisited_out, &ulen,
									  collect_batch_meta, batch_blocknums,
									  linp_offs, collect_calico_prefetch,
									  support, &prev_pref_blk,
									  dist_filter_rel_hash, dist_filter_active,
									  key_hashes_out);
				}
			}
		}
	}

	*unvisited_cnt_out = ulen;
	return true;
}

static pg_attribute_always_inline bool
HnswCollectUnvisitedFromNeighbor(BlockNumber neighborPage, OffsetNumber neighborOffno,
								 uint8 level, uint8 version,
								 const CalicoOptimisticSlot *pre_slot,
								 HnswUnvisited *unvisited_out, int *unvisited_cnt_out,
								 visited_hash *v, Relation index, HnswSupport *support,
								 int m, int lm, int lc,
								 bool collect_batch_meta,
								 BlockNumber *batch_blocknums,
								 uint16 *linp_offs)
{
	return HnswCollectUnvisitedFromNeighborImpl(neighborPage, neighborOffno,
												level, version, pre_slot,
												unvisited_out, unvisited_cnt_out,
												v, index, support, m, lm, lc,
												collect_batch_meta, batch_blocknums, linp_offs,
												true, 0, false, NULL);
}

static pg_attribute_always_inline void
HnswPrefetchLinpSlot(const char *buf_blocks, const CalicoOptimisticSlot *slot,
					 OffsetNumber offno)
{
	if (likely(slot->opt_valid) &&
		likely(offno >= FirstOffsetNumber &&
			   offno <= (BLCKSZ - SizeOfPageHeaderData) / sizeof(ItemIdData)))
	{
		Page		p = CalicoFramePageBase(buf_blocks, slot->frame_id);

		__builtin_prefetch(PageGetItemId(p, offno), 0, 3);
	}
}

/*
 * Resolve a contiguous group of cnt <= 4 resident HnswElementTuple vector
 * pointers without issuing StageB/StageC bursts.
 */
static pg_attribute_always_inline bool
HnswResolveBatchVecs(const HnswUnvisited *unvisited,
					 const CalicoOptimisticSlot *slots,
					 HnswElementTuple *etups,
					 uint16 *limits,
					 const char *buf_blocks,
					 Size tuple_bytes,
					 Size min_valid_bytes,
					 int base, int cnt,
					 const Vector *vecs_out[4])
{
	for (int k = 0; k < cnt; k++)
	{
		int			idx = base + k;
		const CalicoOptimisticSlot *slot = &slots[idx];
		HnswElementTuple etup;
		OffsetNumber offno;
		Page		page;
		ItemIdData	item;
		unsigned	offset;
		unsigned	length;
		Size		limit;

		if (unlikely(!slot->opt_valid || slot->entry_ptr == NULL))
			return false;

		if (etups[idx] != NULL)
		{
			vecs_out[k] = (const Vector *) &etups[idx]->data;
			continue;
		}

		offno = ItemPointerGetOffsetNumber(&unvisited[idx].indextid);
		if (unlikely(offno < FirstOffsetNumber ||
					 offno > (BLCKSZ - SizeOfPageHeaderData) / sizeof(ItemIdData)))
			return false;

		page = CalicoFramePageBase(buf_blocks, slot->frame_id);
		item = *(volatile ItemIdData *) PageGetItemId(page, offno);
		if (unlikely(!ItemIdIsNormal(&item)))
			return false;

		offset = ItemIdGetOffset(&item);
		length = ItemIdGetLength(&item);
		if (unlikely(offset < SizeOfPageHeaderData ||
					 length < sizeof(HnswElementTupleData) ||
					 length < min_valid_bytes ||
					 offset + length > BLCKSZ))
			return false;

		limit = Min(tuple_bytes, (Size) length);
		if (unlikely(limit == 0))
			return false;

		etup = (HnswElementTuple) (page + offset);
		etups[idx] = etup;
		if (limits != NULL)
			limits[idx] = (uint16) limit;
		vecs_out[k] = (const Vector *) &etup->data;
	}
	return true;
}

/*
 * Validate deleted flag and varlena vector headers for a resolved batch before
 * computing distances optimistically.
 */
static pg_attribute_always_inline bool
HnswValidateVecHeaders(HnswElementTuple *etups, const Vector *a_vec,
					   Size vec_size, int base, int cnt)
{
	int16		a_dim = a_vec->dim;
	uint32		expected_vl = (uint32) vec_size;

	for (int k = 0; k < cnt; k++)
	{
		HnswElementTuple etup = etups[base + k];
		const Vector *b_ptr = (const Vector *) &etup->data;
		uint32		vl_len = __atomic_load_n((const uint32 *) &b_ptr->vl_len_, __ATOMIC_RELAXED);
		int16		b_dim = __atomic_load_n((const int16 *) &b_ptr->dim, __ATOMIC_RELAXED);

		if (unlikely(etup->deleted || b_dim != a_dim || b_dim <= 0 ||
					 (vl_len >> 2) != expected_vl || (vl_len & 0x03) != 0))
			return false;
	}
	return true;
}

#if defined(VECTOR_NATIVE_AVX_FMA) || defined(USE_DISPATCH)
#if !defined(VECTOR_NATIVE_AVX_FMA)
VECTOR_TARGET_AVX_FMA
#endif
static inline void
HnswComputeX4DistancesAvxFma(HnswSupport *support, int dim, const float *ax,
							 const Vector *cur_vecs[4],
							 const Vector *next_vecs[4], bool have_next,
							 float dists_out[4])
{
	float		d0, d1, d2, d3;
	const bool	is_l2 = (support->vectorDistance == HNSW_VECTOR_DISTANCE_L2);

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
	if (unlikely(support->isHalfvec))
	{
		const half *hax = (const half *) ax;
		const half *hb0 = ((const HalfVector *) cur_vecs[0])->x;
		const half *hb1 = ((const HalfVector *) cur_vecs[1])->x;
		const half *hb2 = ((const HalfVector *) cur_vecs[2])->x;
		const half *hb3 = ((const HalfVector *) cur_vecs[3])->x;
		const half *hnb0 = have_next ? ((const HalfVector *) next_vecs[0])->x : NULL;
		const half *hnb1 = have_next ? ((const HalfVector *) next_vecs[1])->x : NULL;
		const half *hnb2 = have_next ? ((const HalfVector *) next_vecs[2])->x : NULL;
		const half *hnb3 = have_next ? ((const HalfVector *) next_vecs[3])->x : NULL;

		if (is_l2)
		{
			HalfvecL2SquaredX4F16cInline(dim, hax, hb0, hb1, hb2, hb3,
										 hnb0, hnb1, hnb2, hnb3, have_next,
										 &d0, &d1, &d2, &d3);
			dists_out[0] = d0;
			dists_out[1] = d1;
			dists_out[2] = d2;
			dists_out[3] = d3;
		}
		else
		{
			HalfvecInnerProductX4F16cInline(dim, hax, hb0, hb1, hb2, hb3,
											hnb0, hnb1, hnb2, hnb3, have_next,
											&d0, &d1, &d2, &d3);
			dists_out[0] = -d0;
			dists_out[1] = -d1;
			dists_out[2] = -d2;
			dists_out[3] = -d3;
		}
		return;
	}
#endif

	if (have_next)
	{
		if (is_l2)
			VectorL2SquaredX4AvxFmaPrefetchInline(dim, ax,
												 cur_vecs[0]->x, cur_vecs[1]->x,
												 cur_vecs[2]->x, cur_vecs[3]->x,
												 next_vecs[0]->x, next_vecs[1]->x,
												 next_vecs[2]->x, next_vecs[3]->x,
												 &d0, &d1, &d2, &d3);
		else
			VectorInnerProductX4AvxFmaPrefetchInline(dim, ax,
													 cur_vecs[0]->x, cur_vecs[1]->x,
													 cur_vecs[2]->x, cur_vecs[3]->x,
													 next_vecs[0]->x, next_vecs[1]->x,
													 next_vecs[2]->x, next_vecs[3]->x,
													 &d0, &d1, &d2, &d3);
	}
	else
	{
		if (is_l2)
			VectorL2SquaredX4AvxFmaInline(dim, ax,
										 cur_vecs[0]->x, cur_vecs[1]->x,
										 cur_vecs[2]->x, cur_vecs[3]->x,
										 &d0, &d1, &d2, &d3);
		else
			VectorInnerProductX4AvxFmaInline(dim, ax,
											 cur_vecs[0]->x, cur_vecs[1]->x,
											 cur_vecs[2]->x, cur_vecs[3]->x,
											 &d0, &d1, &d2, &d3);
	}

	if (is_l2)
	{
		dists_out[0] = d0;
		dists_out[1] = d1;
		dists_out[2] = d2;
		dists_out[3] = d3;
	}
	else
	{
		dists_out[0] = -d0;
		dists_out[1] = -d1;
		dists_out[2] = -d2;
		dists_out[3] = -d3;
	}
}

#if !defined(VECTOR_NATIVE_AVX_FMA)
VECTOR_TARGET_AVX_FMA
#endif
static inline void
HnswComputeX2DistancesAvxFma(HnswSupport *support, int dim, const float *ax,
							 const Vector *cur_vecs[4],
							 float dists_out[4])
{
	float		d0, d1;
	const bool	is_l2 = (support->vectorDistance == HNSW_VECTOR_DISTANCE_L2);

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
	if (unlikely(support->isHalfvec))
	{
		const half *hax = (const half *) ax;
		const half *hb0 = ((const HalfVector *) cur_vecs[0])->x;
		const half *hb1 = ((const HalfVector *) cur_vecs[1])->x;

		if (is_l2)
		{
			HalfvecL2SquaredX2F16cInline(dim, hax, hb0, hb1, &d0, &d1);
			dists_out[0] = d0;
			dists_out[1] = d1;
		}
		else
		{
			HalfvecInnerProductX2F16cInline(dim, hax, hb0, hb1, &d0, &d1);
			dists_out[0] = -d0;
			dists_out[1] = -d1;
		}
		return;
	}
#endif

	if (is_l2)
	{
		VectorL2SquaredX2AvxFmaInline(dim, ax, cur_vecs[0]->x, cur_vecs[1]->x, &d0, &d1);
		dists_out[0] = d0;
		dists_out[1] = d1;
	}
	else
	{
		VectorInnerProductX2AvxFmaInline(dim, ax, cur_vecs[0]->x, cur_vecs[1]->x, &d0, &d1);
		dists_out[0] = -d0;
		dists_out[1] = -d1;
	}
}
#endif

static inline void
HnswInitOptDistanceParams(HnswQuery *q, Relation index, HnswSupport *support,
						  bool *canOptDistanceOut, const Vector **queryVecOut,
						  Size *optVecSizeOut, Size *optPrefetchBytesOut)
{
	bool		canOptDistance = false;
	const Vector *queryVec = NULL;
	Size		optVecSize = 0;
	Size		optPrefetchBytes = 0;

	if (calico_enable_optimistic_reads &&
		support != NULL &&
		calico_is_active() && !RelationUsesLocalBuffers(index))
	{
		if (support->vectorDistance != HNSW_VECTOR_DISTANCE_NONE)
		{
			if (DatumGetPointer(q->value) == NULL)
			{
				canOptDistance = true;
				optPrefetchBytes = offsetof(HnswElementTupleData, data);
			}
			else
			{
				queryVec = (const Vector *) DatumGetPointer(q->value);
				if (likely(queryVec->dim > 0))
				{
					optVecSize = support->isHalfvec
						? HALFVEC_SIZE(queryVec->dim)
						: VECTOR_SIZE(queryVec->dim);
					if (likely(optVecSize <= BLCKSZ - offsetof(HnswElementTupleData, data)))
					{
						canOptDistance = true;
						optPrefetchBytes = Min(offsetof(HnswElementTupleData, data) + optVecSize,
											   (Size) BLCKSZ);
					}
				}
			}
		}
		else if (hnsw_enable_prefetch)
		{
			optPrefetchBytes = sizeof(HnswElementTupleData) + 64;
		}
	}

	*canOptDistanceOut = canOptDistance;
	*queryVecOut = queryVec;
	*optVecSizeOut = optVecSize;
	*optPrefetchBytesOut = optPrefetchBytes;
}

#endif							/* HNSWIO_H */
