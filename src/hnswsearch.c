/* Compact candidate HNSW search for on-disk indexes. */
#include "postgres.h"

#include "hnswio.h"
#include "hnswdistfilter.h"
#include "hnswmorphcache.h"
#include "hnswsearch.h"
#include "lib/pairingheap.h"
#include "nodes/pg_list.h"
#include "portability/instr_time.h"
#include "storage/bufmgr.h"
#include <float.h>

#define HNSW_BEAM_BATCH_SIZE			4
#define HNSW_BEAM_PREFETCH_LOOKAHEAD	4
#define HNSW_BEAM_BATCH_SLACK			0.85

static pg_attribute_always_inline bool
HnswLoadElementOptimisticSlotFastImpl(HnswSupport *support, BlockNumber blkno, OffsetNumber offno,
									  const CalicoOptimisticSlot *slot,
									  HnswElementTuple cached_etup,
									  const char *buf_blocks,
									  const Vector *a_vec, Size vec_size,
									  double maxDistance, bool alwaysAdd,
									  bool use_avx_fma,
									  HnswFastCand *cand_out, bool *accepted)
{
	Page		page;
	HnswElementTuple etup;
	double		dist;
	bool		should_add;
	uint8		level = 0;
	uint8		version = 0;
	ItemPointerData nb;

	ItemPointerSetInvalid(&nb);

	if (likely(cached_etup != NULL))
	{
		etup = cached_etup;
	}
	else
	{
		Size		min_bytes;

		if (unlikely(slot == NULL || !slot->opt_valid || slot->entry_ptr == NULL))
			return false;

		page = CalicoFramePageBase(buf_blocks, slot->frame_id);
		min_bytes = likely(a_vec != NULL)
			? (offsetof(HnswElementTupleData, data) + vec_size)
			: offsetof(HnswElementTupleData, data);
		etup = HnswOptimisticItem(page, offno, min_bytes);
		if (unlikely(etup == NULL))
			return false;
	}

	if (unlikely(etup->deleted))
		return false;

	if (likely(a_vec != NULL))
	{
		if (unlikely(!HnswGetDistanceOptimisticImpl(support, a_vec, &etup->data, vec_size, use_avx_fma, &dist)))
			return false;
	}
	else
		dist = 0;

	should_add = (alwaysAdd || dist < maxDistance);
	if (should_add)
	{
		level = etup->level;
		version = etup->version;
		nb = etup->neighbortid;
	}

	if (unlikely(!calico_optimistic_validate(slot->entry_ptr, slot->version)))
		return false;

	if (should_add)
	{
		cand_out->distance = dist;
		cand_out->blkno = blkno;
		cand_out->neighborPage = ItemPointerGetBlockNumber(&nb);
		cand_out->offno = offno;
		cand_out->neighborOffno = ItemPointerGetOffsetNumber(&nb);
		cand_out->level = level;
		cand_out->version = version;
		*accepted = true;
	}
	else
		*accepted = false;

	return true;
}

static pg_attribute_always_inline bool
HnswLoadElementOptimisticSlotFast(HnswSupport *support, BlockNumber blkno, OffsetNumber offno,
								  const CalicoOptimisticSlot *slot,
								  HnswElementTuple cached_etup,
								  const Vector *a_vec, Size vec_size,
								  double maxDistance, bool alwaysAdd,
								  HnswFastCand *cand_out, bool *accepted)
{
	return HnswLoadElementOptimisticSlotFastImpl(support, blkno, offno, slot, cached_etup,
												 BufferBlocks, a_vec, vec_size,
												 maxDistance, alwaysAdd, false,
												 cand_out, accepted);
}

static pg_noinline bool
HnswLoadFastCandSlowImpl(BlockNumber blkno, OffsetNumber offno,
						 HnswQuery * q, Relation index, HnswSupport * support,
						 bool canOptDistance, const Vector *a_vec, Size vec_size,
						 double maxDistance, bool alwaysAdd,
						 const HnswDistFilterQuery *sq, int populate_tier,
						 HnswFastCand *cand_out)
{
	Buffer		buf;
	Page		page;
	HnswElementTuple etup;
	double		dist;

	if (canOptDistance)
	{
		bool		found = false;
		uint64		version = 0;
		uint32		buf_id = 0;
		void	   *entry_ptr = NULL;

		found = calico_optimistic_lookup_handle_frame(&support->read_handle, blkno,
													  &version, &buf_id, &entry_ptr);
		if (found)
		{
			CalicoOptimisticSlot retry_slot;
			bool		accepted = false;

			retry_slot.entry_ptr = (CalicoTranslationEntry *) entry_ptr;
			retry_slot.version = version;
			retry_slot.frame_id = buf_id;
			retry_slot.resident = true;
			retry_slot.opt_valid = true;
			if (populate_tier == 0 &&
				HnswLoadElementOptimisticSlotFast(support, blkno, offno, &retry_slot, NULL,
												  a_vec, vec_size,
												  maxDistance, alwaysAdd,
												  cand_out, &accepted))
				return accepted;
		}
		calico_optimistic_element_fallbacks++;
	}

	buf = ReadBuffer(index, blkno);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);

	etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, offno));
	Assert(HnswIsElementTuple(etup));

	if (unlikely(etup->deleted))
		elog(ERROR, "cannot load deleted element");

	if (DatumGetPointer(q->value) == NULL)
		dist = 0;
	else
		dist = HnswGetDistance(q->value, PointerGetDatum(&etup->data), support);

	if (populate_tier > 0 && sq != NULL && DatumGetPointer(q->value) != NULL)
		HnswDistFilterInsertPinned(sq, blkno, offno, (uint8) (populate_tier - 1), etup->data.x);

	if (alwaysAdd || dist < maxDistance)
	{
		cand_out->distance = dist;
		cand_out->blkno = blkno;
		cand_out->neighborPage = ItemPointerGetBlockNumber(&etup->neighbortid);
		cand_out->offno = offno;
		cand_out->neighborOffno = ItemPointerGetOffsetNumber(&etup->neighbortid);
		cand_out->level = etup->level;
		cand_out->version = etup->version;
		UnlockReleaseBuffer(buf);
		return true;
	}

	UnlockReleaseBuffer(buf);
	return false;
}

static pg_attribute_always_inline bool
HnswLoadFastCandSlow(BlockNumber blkno, OffsetNumber offno,
					 HnswQuery * q, Relation index, HnswSupport * support,
					 bool canOptDistance, const Vector *a_vec, Size vec_size,
					 double maxDistance, bool alwaysAdd,
					 HnswFastCand *cand_out)
{
	return HnswLoadFastCandSlowImpl(blkno, offno, q, index, support,
									canOptDistance, a_vec, vec_size,
									maxDistance, alwaysAdd, NULL, 0, cand_out);
}

static pg_noinline void
HnswEvalAsyncUnvisitedBatchFast(HnswQuery * q, int ef, int lc,
								Relation index, HnswSupport * support,
								bool canOptDistance, const Vector *queryVec,
								Size optVecSize, Size optPrefetchBytes,
								HnswUnvisited * unvisited, int unvisitedLength,
								CalicoOptimisticSlot *unvisited_slots,
								CalicoAsyncBatch *async_batch,
								HnswFastCand **c_heap_ptr, int *clen, int *ccap, bool *c_on_stack,
								HnswFastResultCand *w_heap, int *wlen)
{
	bool		processed[HNSW_MAX_M * 2];
	int			res_idxs[HNSW_MAX_M * 2];
	int			n_res = 0;
	int			rem_idxs[HNSW_MAX_M * 2];
	BlockNumber rem_blks[HNSW_MAX_M * 2];
	CalicoOptimisticSlot rem_slots[HNSW_MAX_M * 2];
	int			n_rem = 0;

	for (int i = 0; i < unvisitedLength; i++)
	{
		processed[i] = false;
		if (unvisited_slots[i].resident && unvisited_slots[i].opt_valid)
			res_idxs[n_res++] = i;
	}

	/* Phase 1: evaluate resident neighbors concurrently with io_uring NVMe reads */
	for (int r = 0; r < n_res; r++)
	{
		int			idx = res_idxs[r];
		ItemPointer indextid = &unvisited[idx].indextid;
		BlockNumber blkno = ItemPointerGetBlockNumber(indextid);
		OffsetNumber offno = ItemPointerGetOffsetNumber(indextid);
		HnswFastCand cand;
		bool		accepted = false;
		bool		alwaysAdd = (*wlen < ef);
		double		maxDist = alwaysAdd ? 0.0 : w_heap[0].distance;

		if (hnsw_enable_prefetch && r + HNSW_PREFETCH_AHEAD < n_res)
		{
			int			p_idx = res_idxs[r + HNSW_PREFETCH_AHEAD];

			HnswPrefetchSlotTuple(&unvisited_slots[p_idx],
								  ItemPointerGetOffsetNumber(&unvisited[p_idx].indextid),
								  optPrefetchBytes);
		}

		if (canOptDistance &&
			HnswLoadElementOptimisticSlotFast(support, blkno, offno, &unvisited_slots[idx], NULL,
											  queryVec, optVecSize,
											  maxDist, alwaysAdd,
											  &cand, &accepted))
		{
			processed[idx] = true;
			if (accepted)
				HnswFastCommitCand(&cand, ef, lc,
								   c_heap_ptr, clen, ccap, c_on_stack,
								   w_heap, wlen);
		}
	}

	/* Phase 2: wait for async reads, mark frames ready & release pins */
	CalicoAsyncBatchFinish(async_batch);

	for (int i = 0; i < unvisitedLength; i++)
	{
		if (!processed[i])
		{
			rem_idxs[n_rem] = i;
			rem_blks[n_rem] = ItemPointerGetBlockNumber(&unvisited[i].indextid);
			n_rem++;
		}
	}

	if (n_rem > 0)
	{
		if (support != NULL)
		{
			calico_optimistic_lookup_batch_slots(&support->read_handle,
												 rem_blks, n_rem, rem_slots);
			for (int k = 0; k < n_rem; k++)
				unvisited_slots[rem_idxs[k]] = rem_slots[k];
		}

		if (hnsw_enable_prefetch)
		{
			int			prime = Min(n_rem, HNSW_PREFETCH_AHEAD);

			for (int k = 0; k < prime; k++)
			{
				int			p_idx = rem_idxs[k];

				HnswPrefetchSlotTuple(&unvisited_slots[p_idx],
									  ItemPointerGetOffsetNumber(&unvisited[p_idx].indextid),
									  optPrefetchBytes);
			}
		}

		for (int k = 0; k < n_rem; k++)
		{
			int			idx = rem_idxs[k];
			BlockNumber blkno = rem_blks[k];
			OffsetNumber offno = ItemPointerGetOffsetNumber(&unvisited[idx].indextid);
			HnswFastCand cand;
			bool		accepted = false;
			bool		alwaysAdd = (*wlen < ef);
			double		maxDist = alwaysAdd ? 0.0 : w_heap[0].distance;

			if (hnsw_enable_prefetch && k + HNSW_PREFETCH_AHEAD < n_rem)
			{
				int			p_idx = rem_idxs[k + HNSW_PREFETCH_AHEAD];

				HnswPrefetchSlotTuple(&unvisited_slots[p_idx],
									  ItemPointerGetOffsetNumber(&unvisited[p_idx].indextid),
									  optPrefetchBytes);
			}

			if (canOptDistance &&
				HnswLoadElementOptimisticSlotFast(support, blkno, offno, &unvisited_slots[idx], NULL,
												  queryVec, optVecSize,
												  maxDist, alwaysAdd,
												  &cand, &accepted))
			{
				if (accepted)
					HnswFastCommitCand(&cand, ef, lc,
									   c_heap_ptr, clen, ccap, c_on_stack,
									   w_heap, wlen);
			}
			else if (HnswLoadFastCandSlow(blkno, offno, q, index, support,
										  canOptDistance, queryVec, optVecSize,
										  maxDist, alwaysAdd, &cand))
			{
				HnswFastCommitCand(&cand, ef, lc,
								   c_heap_ptr, clen, ccap, c_on_stack,
								   w_heap, wlen);
			}
		}
	}
}

static pg_attribute_always_inline bool
HnswResolveVerifyBatchVecs(const HnswUnvisited *unvisited,
						   const CalicoOptimisticSlot *slots,
						   HnswElementTuple *etups,
						   uint16 *limits,
						   const char *buf_blocks,
						   Size tuple_bytes,
						   Size min_valid_bytes,
						   const uint8 *verify_idxs,
						   int base, int cnt,
						   const Vector *vecs_out[4])
{
	for (int k = 0; k < cnt; k++)
	{
		int			idx = verify_idxs[base + k];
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
		__builtin_prefetch((const char *) etup, 0, 2);
		vecs_out[k] = (const Vector *) &etup->data;
	}
	return true;
}

static pg_attribute_always_inline bool
HnswValidateVerifyHeaders(HnswElementTuple *etups, const Vector *a_vec,
						  Size vec_size, const uint8 *verify_idxs,
						  int base, int cnt)
{
	int16		a_dim = a_vec->dim;
	uint32		expected_vl = (uint32) vec_size;

	for (int k = 0; k < cnt; k++)
	{
		HnswElementTuple etup = etups[verify_idxs[base + k]];
		const Vector *b_ptr = (const Vector *) &etup->data;
		uint32		vl_len = __atomic_load_n((const uint32 *) &b_ptr->vl_len_, __ATOMIC_RELAXED);
		int16		b_dim = __atomic_load_n((const int16 *) &b_ptr->dim, __ATOMIC_RELAXED);

		if (unlikely(etup->deleted || b_dim != a_dim || b_dim <= 0 ||
					 (vl_len >> 2) != expected_vl || (vl_len & 0x03) != 0))
			return false;
	}
	return true;
}

static pg_attribute_always_inline void
HnswFinishPipePrefetch(const char *buf_blocks, CalicoReadHandle *read_handle,
					   int m, int lm, int unvisitedLength,
					   BlockNumber p0_page, OffsetNumber p0_off,
					   uint8 p0_level, int p0_stage, int p0_at_i, uint32 p0_buf_id)
{
	if (p0_stage == 2)
		HnswPrefetchNextNeighborTuple(buf_blocks, p0_buf_id, p0_off, p0_level, m, lm);
	else if (p0_stage == 1 && (unvisitedLength - p0_at_i) >= 2)
	{
		uint64		opt_ver;
		void	   *entry_ptr;

		if (likely(calico_optimistic_lookup_handle_frame(read_handle, p0_page,
														 &opt_ver, &p0_buf_id, &entry_ptr)) &&
			likely(p0_off >= FirstOffsetNumber &&
				   p0_off <= (BLCKSZ - SizeOfPageHeaderData) / sizeof(ItemIdData)))
			__builtin_prefetch(PageGetItemId(CalicoFramePageBase(buf_blocks, p0_buf_id), p0_off), 0, 3);
	}
}

#ifdef HNSW_DIST_FILTER_CAN_AVX2
static pg_attribute_always_inline HNSW_DIST_FILTER_TARGET_AVX2 void
HnswVerifyDistFilteredSubsetAvx2(HnswQuery *q, int ef, int lc, int m, int lm,
								   Relation index, HnswSupport *support,
								   const HnswUnvisited *unvisited,
								   CalicoOptimisticSlot *unvisited_slots,
								   HnswElementTuple *cand_etups, uint16 *cand_limits,
								   const Vector *queryVec, Size optVecSize,
								   Size optPrefetchBytes, Size minValidBytes,
								   const char *buf_blocks, CalicoReadHandle *read_handle,
								   bool doPipe, const HnswDistFilterQuery *sq,
								   int32 *slot_idxs, const uint8 *sub_idxs, int n_sub,
								   BlockNumber *p0_page_ptr, OffsetNumber *p0_off_ptr,
								   uint8 *p0_level_ptr, int *p0_stage_ptr,
								   int *p0_at_i_ptr, uint32 *p0_buf_id_ptr,
								   HnswFastCand **c_heap_ptr, int *clen_ptr,
								   int *ccap_ptr, bool *c_on_stack_ptr,
								   HnswFastResultCand *w_heap, int *wlen_ptr)
{
	int			vi = 0;

	if (n_sub >= 2)
	{
		const Vector *cur_vecs[4];
		int			init_cnt = Min(4, n_sub);
		bool		have_cur = HnswResolveVerifyBatchVecs(unvisited, unvisited_slots,
														  cand_etups, cand_limits, buf_blocks,
														  optPrefetchBytes, minValidBytes,
														  sub_idxs, 0, init_cnt, cur_vecs) &&
			HnswValidateVerifyHeaders(cand_etups, queryVec, optVecSize, sub_idxs, 0, init_cnt);

		if (have_cur)
		{
			for (int k = init_cnt; k < 4; k++)
				cur_vecs[k] = cur_vecs[0];
		}

		while (have_cur && vi + 1 < n_sub)
		{
			const Vector *next_vecs[4];
			int			cur_cnt = Min(4, n_sub - vi);
			int			rem_next = n_sub - (vi + cur_cnt);
			int			next_cnt = Min(4, rem_next);
			bool		have_next = false;
			float		dists[4];

			if (*p0_stage_ptr == 2 && (vi - *p0_at_i_ptr) >= 4)
			{
				HnswPrefetchNextNeighborTuple(buf_blocks, *p0_buf_id_ptr, *p0_off_ptr,
											  *p0_level_ptr, m, lm);
				*p0_stage_ptr = 3;
			}

			if (next_cnt >= 2)
			{
				have_next = HnswResolveVerifyBatchVecs(unvisited, unvisited_slots,
													   cand_etups, cand_limits, buf_blocks,
													   optPrefetchBytes, minValidBytes,
													   sub_idxs, vi + cur_cnt, next_cnt, next_vecs);
				if (have_next)
				{
					for (int k = next_cnt; k < 4; k++)
						next_vecs[k] = next_vecs[0];
				}
			}

			if (cur_cnt == 2 && !have_next)
				HnswComputeX2DistancesAvxFma(support, queryVec->dim, queryVec->x,
											 cur_vecs, dists);
			else
				HnswComputeX4DistancesAvxFma(support, queryVec->dim, queryVec->x,
											 cur_vecs, next_vecs, have_next, dists);

			for (int k = 0; k < cur_cnt; k++)
			{
				int			idx = sub_idxs[vi + k];
				HnswElementTuple etup = cand_etups[idx];
				double		dist = (double) dists[k];
				bool		alwaysAdd = (*wlen_ptr < ef);
				double		maxDist = alwaysAdd ? 0.0 : w_heap[0].distance;
				bool		should_add = (alwaysAdd || dist < maxDist);
				uint8		level = 0;
				uint8		version = 0;
				ItemPointerData nb;

				ItemPointerSetInvalid(&nb);
				if (should_add)
				{
					level = etup->level;
					version = etup->version;
					nb = etup->neighbortid;
				}

				if (unlikely(!calico_optimistic_validate(unvisited_slots[idx].entry_ptr,
														 unvisited_slots[idx].version)))
				{
					const ItemPointerData *indextid = &unvisited[idx].indextid;
					HnswFastCand cand;

					if (HnswLoadFastCandSlowImpl(ItemPointerGetBlockNumber(indextid),
												 ItemPointerGetOffsetNumber(indextid),
												 q, index, support,
												 true, queryVec, optVecSize,
												 maxDist, alwaysAdd,
												 sq, slot_idxs[idx] < 0 ? -slot_idxs[idx] : 0,
												 &cand))
					{
						HnswFastCommitCand(&cand, ef, lc,
										   c_heap_ptr, clen_ptr, ccap_ptr, c_on_stack_ptr,
										   w_heap, wlen_ptr);
						if (doPipe &&
							((*c_heap_ptr)[0].neighborPage != *p0_page_ptr ||
							 (*c_heap_ptr)[0].neighborOffno != *p0_off_ptr))
						{
							*p0_page_ptr = (*c_heap_ptr)[0].neighborPage;
							*p0_off_ptr = (*c_heap_ptr)[0].neighborOffno;
							*p0_level_ptr = (*c_heap_ptr)[0].level;
							calico_optimistic_prefetch_block(read_handle, *p0_page_ptr);
							*p0_stage_ptr = 1;
							*p0_at_i_ptr = idx;
						}
					}
				}
				else
				{
					if (slot_idxs[idx] < 0)
					{
						const ItemPointerData *indextid = &unvisited[idx].indextid;

						HnswDistFilterInsert(sq,
										 ItemPointerGetBlockNumber(indextid),
										 ItemPointerGetOffsetNumber(indextid),
										 unvisited_slots[idx].entry_ptr,
										 unvisited_slots[idx].version,
										 (uint8) (-slot_idxs[idx] - 1),
										 etup->data.x);
					}
					if (should_add && likely(ItemPointerIsValid(&nb)))
					{
						HnswFastCand cand;

						cand.distance = dist;
						cand.blkno = ItemPointerGetBlockNumber(&unvisited[idx].indextid);
						cand.offno = ItemPointerGetOffsetNumber(&unvisited[idx].indextid);
						cand.level = level;
						cand.version = version;
						cand.neighborPage = ItemPointerGetBlockNumber(&nb);
						cand.neighborOffno = ItemPointerGetOffsetNumber(&nb);
						HnswFastCommitCand(&cand, ef, lc,
										   c_heap_ptr, clen_ptr, ccap_ptr, c_on_stack_ptr,
										   w_heap, wlen_ptr);
						if (doPipe &&
							((*c_heap_ptr)[0].neighborPage != *p0_page_ptr ||
							 (*c_heap_ptr)[0].neighborOffno != *p0_off_ptr))
						{
							*p0_page_ptr = (*c_heap_ptr)[0].neighborPage;
							*p0_off_ptr = (*c_heap_ptr)[0].neighborOffno;
							*p0_level_ptr = (*c_heap_ptr)[0].level;
							calico_optimistic_prefetch_block(read_handle, *p0_page_ptr);
							*p0_stage_ptr = 1;
							*p0_at_i_ptr = idx;
						}
					}
				}
			}

			vi += cur_cnt;
			if (have_next && next_cnt >= 2)
			{
				cur_vecs[0] = next_vecs[0];
				cur_vecs[1] = next_vecs[1];
				cur_vecs[2] = next_vecs[2];
				cur_vecs[3] = next_vecs[3];
				have_cur = HnswValidateVerifyHeaders(cand_etups, queryVec, optVecSize,
													 sub_idxs, vi, next_cnt);
			}
			else
				have_cur = false;
		}
	}

	for (; vi < n_sub; vi++)
	{
		int			idx = sub_idxs[vi];
		const ItemPointerData *indextid = &unvisited[idx].indextid;
		BlockNumber blkno = ItemPointerGetBlockNumber(indextid);
		OffsetNumber offno = ItemPointerGetOffsetNumber(indextid);
		HnswFastCand cand;
		bool		accepted = false;
		bool		alwaysAdd = (*wlen_ptr < ef);
		double		maxDist = alwaysAdd ? 0.0 : w_heap[0].distance;

		if (HnswLoadElementOptimisticSlotFastImpl(support, blkno, offno, &unvisited_slots[idx],
												  cand_etups[idx], buf_blocks,
												  queryVec, optVecSize,
												  maxDist, alwaysAdd,
												  true,
												  &cand, &accepted))
		{
			if (slot_idxs[idx] < 0)
			{
				HnswElementTuple etup_ins = cand_etups[idx];

				if (etup_ins == NULL && unvisited_slots[idx].opt_valid)
					etup_ins = (HnswElementTuple) HnswOptimisticItem(
						CalicoFramePageBase(buf_blocks, unvisited_slots[idx].frame_id),
						offno, minValidBytes);
				if (etup_ins != NULL)
					HnswDistFilterInsert(sq, blkno, offno,
									 unvisited_slots[idx].entry_ptr,
									 unvisited_slots[idx].version,
									 (uint8) (-slot_idxs[idx] - 1),
									 etup_ins->data.x);
			}
			if (accepted)
			{
				HnswFastCommitCand(&cand, ef, lc,
								   c_heap_ptr, clen_ptr, ccap_ptr, c_on_stack_ptr,
								   w_heap, wlen_ptr);
				if (doPipe &&
					((*c_heap_ptr)[0].neighborPage != *p0_page_ptr ||
					 (*c_heap_ptr)[0].neighborOffno != *p0_off_ptr))
				{
					*p0_page_ptr = (*c_heap_ptr)[0].neighborPage;
					*p0_off_ptr = (*c_heap_ptr)[0].neighborOffno;
					*p0_level_ptr = (*c_heap_ptr)[0].level;
					calico_optimistic_prefetch_block(read_handle, *p0_page_ptr);
					*p0_stage_ptr = 1;
					*p0_at_i_ptr = idx;
				}
			}
		}
		else if (HnswLoadFastCandSlowImpl(blkno, offno, q, index, support,
											true, queryVec, optVecSize,
											maxDist, alwaysAdd,
											sq, slot_idxs[idx] < 0 ? -slot_idxs[idx] : 0,
											&cand))
		{
			HnswFastCommitCand(&cand, ef, lc,
							   c_heap_ptr, clen_ptr, ccap_ptr, c_on_stack_ptr,
							   w_heap, wlen_ptr);
			if (doPipe &&
				((*c_heap_ptr)[0].neighborPage != *p0_page_ptr ||
				 (*c_heap_ptr)[0].neighborOffno != *p0_off_ptr))
			{
				*p0_page_ptr = (*c_heap_ptr)[0].neighborPage;
				*p0_off_ptr = (*c_heap_ptr)[0].neighborOffno;
				*p0_level_ptr = (*c_heap_ptr)[0].level;
				calico_optimistic_prefetch_block(read_handle, *p0_page_ptr);
				*p0_stage_ptr = 1;
				*p0_at_i_ptr = idx;
			}
		}
	}
}

static pg_noinline HNSW_DIST_FILTER_TARGET_AVX2 void
HnswVerifyDistFilteredCandidates(HnswQuery *q, int ef, int lc, int m, int lm,
							 Relation index, HnswSupport *support,
							 const HnswUnvisited *unvisited, int unvisitedLength,
							 CalicoOptimisticSlot *unvisited_slots,
							 HnswElementTuple *cand_etups, uint16 *cand_limits,
							 const Vector *queryVec, Size optVecSize,
							 Size optPrefetchBytes, Size minValidBytes,
							 const char *buf_blocks, CalicoReadHandle *read_handle,
							 bool doPipe, const HnswDistFilterQuery *sq,
							 CalicoAsyncBatch **async_batch_ptr,
							 int32 *slot_idxs, const uint8 *verify_idxs, int n_verify,
							 BlockNumber p0_page, OffsetNumber p0_off,
							 uint8 p0_level, int p0_stage, int p0_at_i, uint32 p0_buf_id,
							 HnswFastCand **c_heap_ptr, int *clen_ptr,
							 int *ccap_ptr, bool *c_on_stack_ptr,
							 HnswFastResultCand *w_heap, int *wlen_ptr)
{
	BlockNumber verify_blks[HNSW_MAX_M * 2];
	uint16		verify_linps[HNSW_MAX_M * 2];
	CalicoOptimisticSlot verify_slots[HNSW_MAX_M * 2];
	bool		all_opt = true;

	for (int k = 0; k < n_verify; k++)
	{
		int			idx = verify_idxs[k];
		const ItemPointerData *tid = &unvisited[idx].indextid;
		BlockNumber blkno = ItemPointerGetBlockNumber(tid);
		OffsetNumber offno = ItemPointerGetOffsetNumber(tid);

		verify_blks[k] = blkno;
		verify_linps[k] = likely(offno >= FirstOffsetNumber &&
								 offno <= (BLCKSZ - SizeOfPageHeaderData) / sizeof(ItemIdData))
			? (uint16) (offsetof(PageHeaderData, pd_linp) + (offno - 1) * sizeof(ItemIdData))
			: 0;
		cand_etups[idx] = NULL;
		cand_limits[idx] = 0;
	}

	(void) calico_optimistic_lookup_batch_slots_noprefetch_linp(read_handle,
															   verify_blks,
															   n_verify,
															   verify_slots,
															   verify_linps);
	for (int k = 0; k < n_verify; k++)
	{
		unvisited_slots[verify_idxs[k]] = verify_slots[k];
		if (unlikely(!verify_slots[k].resident || !verify_slots[k].opt_valid))
			all_opt = false;
	}

	if (p0_stage == 1)
	{
		uint64		opt_ver;
		void	   *entry_ptr;

		if (likely(calico_optimistic_lookup_handle_frame(read_handle, p0_page,
														 &opt_ver, &p0_buf_id, &entry_ptr)) &&
			likely(p0_off >= FirstOffsetNumber &&
				   p0_off <= (BLCKSZ - SizeOfPageHeaderData) / sizeof(ItemIdData)))
		{
			__builtin_prefetch(PageGetItemId(CalicoFramePageBase(buf_blocks, p0_buf_id), p0_off), 0, 3);
			p0_stage = 2;
			p0_at_i = 0;
		}
		else
			p0_stage = -1;
	}

	if (likely(all_opt))
	{
		HnswVerifyDistFilteredSubsetAvx2(q, ef, lc, m, lm, index, support,
										 unvisited, unvisited_slots,
										 cand_etups, cand_limits,
										 queryVec, optVecSize,
										 optPrefetchBytes, minValidBytes,
										 buf_blocks, read_handle, doPipe, sq,
										 slot_idxs, verify_idxs, n_verify,
										 &p0_page, &p0_off, &p0_level,
										 &p0_stage, &p0_at_i, &p0_buf_id,
										 c_heap_ptr, clen_ptr, ccap_ptr, c_on_stack_ptr,
										 w_heap, wlen_ptr);
	}
	else
	{
		BlockNumber missing_blocks[HNSW_MAX_M * 2 + 8];
		uint8		res_idxs[HNSW_MAX_M * 2];
		uint8		rem_idxs[HNSW_MAX_M * 2];
		BlockNumber rem_blks[HNSW_MAX_M * 2];
		uint16		rem_linps[HNSW_MAX_M * 2];
		CalicoOptimisticSlot rem_slots[HNSW_MAX_M * 2];
		int			missing_count = 0;
		int			n_res = 0;
		int			n_rem = 0;
		CalicoAsyncBatch *batch = NULL;

		for (int k = 0; k < n_verify; k++)
		{
			uint8		idx = verify_idxs[k];

			if (verify_slots[k].resident && verify_slots[k].opt_valid)
				res_idxs[n_res++] = idx;
			else
			{
				if (!verify_slots[k].resident)
					missing_blocks[missing_count++] = verify_blks[k];
				rem_idxs[n_rem] = idx;
				rem_blks[n_rem] = verify_blks[k];
				rem_linps[n_rem] = verify_linps[k];
				n_rem++;
			}
		}

		if (missing_count > 0)
		{
			if (HNSW_BEAM_PREFETCH_LOOKAHEAD > 0 && c_heap_ptr != NULL && clen_ptr != NULL && *clen_ptr > 0)
			{
				BlockNumber look_blks[8];
				CalicoOptimisticSlot look_slots[8];
				int			n_look = Min(*clen_ptr, 8);
				int			n_probe = 0;

				for (int hi = 0; hi < n_look; hi++)
				{
					const HnswFastCand *hc = &(*c_heap_ptr)[hi];

					if (*wlen_ptr >= ef && hc->distance > w_heap[0].distance)
						continue;
					if (hc->neighborPage == InvalidBlockNumber)
						continue;
					look_blks[n_probe++] = hc->neighborPage;
				}
				if (n_probe > 0)
				{
					int			added = 0;
					int			limit = Min(HNSW_BEAM_PREFETCH_LOOKAHEAD,
											(int) lengthof(missing_blocks) - missing_count);

					(void) calico_optimistic_lookup_batch_slots_noprefetch(read_handle, look_blks,
																			   n_probe, look_slots);
					for (int k = 0; k < n_probe && added < limit; k++)
					{
						if (!look_slots[k].resident)
						{
							missing_blocks[missing_count++] = look_blks[k];
							added++;
						}
					}
				}
			}

			if (async_batch_ptr != NULL)
			{
				if (*async_batch_ptr == NULL)
					*async_batch_ptr = (CalicoAsyncBatch *) palloc(sizeof(CalicoAsyncBatch));
				batch = *async_batch_ptr;
				CalicoAsyncBatchStart(batch,
									  RelationGetSmgr(index),
									  index->rd_rel->relpersistence,
									  MAIN_FORKNUM,
									  missing_blocks,
									  missing_count);
			}
			else
			{
				CalicoReadBuffersAsync(RelationGetSmgr(index),
									   index->rd_rel->relpersistence,
									   MAIN_FORKNUM,
									   missing_blocks,
									   missing_count);
			}
		}

		/* Phase 1: evaluate resident survivors concurrently with io_uring NVMe reads */
		if (n_res > 0)
			HnswVerifyDistFilteredSubsetAvx2(q, ef, lc, m, lm, index, support,
											 unvisited, unvisited_slots,
											 cand_etups, cand_limits,
											 queryVec, optVecSize,
											 optPrefetchBytes, minValidBytes,
											 buf_blocks, read_handle, doPipe, sq,
											 slot_idxs, res_idxs, n_res,
											 &p0_page, &p0_off, &p0_level,
											 &p0_stage, &p0_at_i, &p0_buf_id,
											 c_heap_ptr, clen_ptr, ccap_ptr, c_on_stack_ptr,
											 w_heap, wlen_ptr);

		/* Phase 2: complete io_uring group reads, mark frames ready & evaluate fetched survivors */
		if (batch != NULL && batch->active)
			CalicoAsyncBatchFinish(batch);

		if (n_rem > 0)
		{
			(void) calico_optimistic_lookup_batch_slots_noprefetch_linp(read_handle,
																	   rem_blks,
																	   n_rem,
																	   rem_slots,
																	   rem_linps);
			for (int k = 0; k < n_rem; k++)
				unvisited_slots[rem_idxs[k]] = rem_slots[k];

			HnswVerifyDistFilteredSubsetAvx2(q, ef, lc, m, lm, index, support,
											 unvisited, unvisited_slots,
											 cand_etups, cand_limits,
											 queryVec, optVecSize,
											 optPrefetchBytes, minValidBytes,
											 buf_blocks, read_handle, doPipe, sq,
											 slot_idxs, rem_idxs, n_rem,
											 &p0_page, &p0_off, &p0_level,
											 &p0_stage, &p0_at_i, &p0_buf_id,
											 c_heap_ptr, clen_ptr, ccap_ptr, c_on_stack_ptr,
											 w_heap, wlen_ptr);
		}
	}

	HnswFinishPipePrefetch(buf_blocks, read_handle, m, lm, unvisitedLength,
						   p0_page, p0_off, p0_level, p0_stage, p0_at_i, p0_buf_id);
}

#define HNSW_DEFINE_DIST_FILTERED_RESIDENT(FN_NAME, ATTR, TRY_B3_FN, TRY_B2_FN, TRY_LO_FN) \
static pg_noinline ATTR void \
FN_NAME(HnswQuery *q, int ef, int lc, int m, int lm, \
		Relation index, HnswSupport *support, \
		const HnswUnvisited *unvisited, int unvisitedLength, \
		CalicoOptimisticSlot *unvisited_slots, \
		HnswElementTuple *cand_etups, uint16 *cand_limits, \
		const Vector *queryVec, Size optVecSize, \
		Size optPrefetchBytes, Size minValidBytes, \
		const char *buf_blocks, CalicoReadHandle *read_handle, \
		bool doPipe, HnswDistFilterQuery *sq, \
		CalicoAsyncBatch **async_batch_ptr, const uint64 *key_hashes, \
		BlockNumber p0_page, OffsetNumber p0_off, \
		uint8 p0_level, int p0_stage, int p0_at_i, uint32 p0_buf_id, \
		HnswFastCand **c_heap_ptr, int *clen_ptr, \
		int *ccap_ptr, bool *c_on_stack_ptr, \
		HnswFastResultCand *w_heap, int *wlen_ptr) \
{ \
	int32		slot_idxs[HNSW_MAX_M * 2]; \
	uint8		hit_idxs[HNSW_MAX_M * 2]; \
	uint8		verify_idxs[HNSW_MAX_M * 2]; \
	HnswDistFilterStage1State b2_cands[HNSW_MAX_M * 2]; \
	HnswDistFilterStage1State lo2_cands[HNSW_MAX_M * 2]; \
	int			n_hits = 0; \
	int			n_b2 = 0; \
	int			n_lo2 = 0; \
	int			n_verify = 0; \
	uint32		st_hits = 0; \
	uint32		st_b3 = 0; \
	uint32		st_b2 = 0; \
	uint32		st_lo2 = 0; \
	uint32		st_sa = 0; \
	const bool	can_prune = (*wlen_ptr >= ef); \
	for (int j = 0; j < unvisitedLength; j++) \
	{ \
		uint64		kh = key_hashes[j]; \
		uint64		tag = HnswDistFilterTag64FromHash(kh, 0); \
		int32		sidx = HnswDistFilterLookupFromHashAvx2(sq, kh, tag); \
		slot_idxs[j] = sidx; \
		if (can_prune && sidx >= 0) \
		{ \
			hit_idxs[n_hits++] = (uint8) j; \
			HnswDistFilterPrefetchSlotHeader(sq, sidx); \
		} \
		else \
		{ \
			verify_idxs[n_verify++] = (uint8) j; \
			calico_optimistic_prefetch_block(read_handle, \
											 ItemPointerGetBlockNumber(&unvisited[j].indextid)); \
		} \
	} \
	if (n_hits > 0 && sq->filter_mode != HNSW_DF_MODE_BITPLANE) \
	{ \
		int			prime_s = Min(n_hits, 3); \
		const float half_q_minus_max = sq->is_l2 ? \
			0.5f * (sq->norm2_q - (float) w_heap[0].distance) : \
			-(float) w_heap[0].distance; \
		const HnswDistFilterOps *ops = sq->ops; \
		const int	max_tiers = (ops->eval_tier != NULL) ? (int) sq->sp_max_tiers : 1; \
		for (int k = 0; k < prime_s; k++) \
			ops->prefetch_payload(sq, slot_idxs[hit_idxs[k]]); \
		for (int k = 0; k < n_hits; k++) \
		{ \
			int			j = (int) hit_idxs[k]; \
			const ItemPointerData *tid = &unvisited[j].indextid; \
			BlockNumber blkno = ItemPointerGetBlockNumber(tid); \
			OffsetNumber offno = ItemPointerGetOffsetNumber(tid); \
			HnswDistFilterStage1State st; \
			int			res; \
			if (k + 3 < n_hits) \
				ops->prefetch_payload(sq, slot_idxs[hit_idxs[k + 3]]); \
			st.needs_upgrade = false; \
			res = ops->eval_cand(sq, slot_idxs[j], blkno, offno, half_q_minus_max, &st); \
			if (likely(res > 0)) \
			{ \
				st.l1_was_hot = HnswDistFilterCheckAndMarkRef(slot_idxs[j]); \
				st_hits++; \
			} \
			if (res == 1) \
				st_b3++; \
			else if (res == 3 && max_tiers >= 2) \
			{ \
				uint64		kh_l2 = HnswDistFilterTierHashFromL1(key_hashes[j], 1); \
				uint64		tag_l2 = HnswDistFilterTag64FromHash(kh_l2, 0); \
				int32		sidx_l2 = HnswDistFilterLookupFromHashAvx2(sq, kh_l2, tag_l2); \
				if (sidx_l2 >= 0) \
				{ \
					st.slot_idx = slot_idxs[j]; \
					st.cand_idx = (uint8) j; \
					st.l2_slot_idx = sidx_l2; \
					b2_cands[n_b2++] = st; \
					HnswDistFilterPrefetchSlotL2(sq, sidx_l2, sq->b1_lines); \
				} \
				else \
				{ \
					if (st.needs_upgrade) \
						slot_idxs[j] = -1; \
					else if (st.l1_was_hot) \
						slot_idxs[j] = -2; \
					verify_idxs[n_verify++] = (uint8) j; \
					calico_optimistic_prefetch_block(read_handle, blkno); \
				} \
			} \
			else \
			{ \
				if (res == 0 || st.needs_upgrade) \
					slot_idxs[j] = -1; \
				else if (res == 2 || res == 3) \
					st_sa++; \
				verify_idxs[n_verify++] = (uint8) j; \
				calico_optimistic_prefetch_block(read_handle, blkno); \
			} \
		} \
		if (n_b2 > 0) \
		{ \
			HnswDistFilterStage1State tier_next[HNSW_MAX_M * 2]; \
			int			n_cur = n_b2; \
			for (int tier = 1; tier < max_tiers && n_cur > 0; tier++) \
			{ \
				int			n_next = 0; \
				for (int k = 0; k < n_cur; k++) \
				{ \
					HnswDistFilterStage1State *st = &b2_cands[k]; \
					int			j = (int) st->cand_idx; \
					int			res = ops->eval_tier(sq, st, (uint8) tier, half_q_minus_max); \
					if (res == 1) \
					{ \
						if (tier == 1) \
							st_b2++; \
						else \
							st_lo2++; \
					} \
					else if (res == 3 && (tier + 1) < max_tiers) \
					{ \
						uint8		nt = (uint8) (tier + 1); \
						uint64		kh_nt = HnswDistFilterTierHashFromL1(key_hashes[j], nt); \
						uint64		tag_nt = HnswDistFilterTag64FromHash(kh_nt, 0); \
						int32		sidx_nt = HnswDistFilterLookupFromHashAvx2(sq, kh_nt, tag_nt); \
						if (sidx_nt >= 0) \
						{ \
							st->l2_slot_idx = sidx_nt; \
							tier_next[n_next++] = *st; \
							HnswDistFilterPrefetchSlotL2(sq, sidx_nt, sq->b1_lines); \
						} \
						else \
						{ \
							if (st->needs_upgrade) \
								slot_idxs[j] = -1; \
							else if (st->l1_was_hot) \
								slot_idxs[j] = -(int32) (nt + 1U); \
							verify_idxs[n_verify++] = (uint8) j; \
							calico_optimistic_prefetch_block(read_handle, st->blkno); \
						} \
					} \
					else \
					{ \
						if (res == 0 || st->needs_upgrade) \
							slot_idxs[j] = -1; \
						else \
							st_sa++; \
						if (res == 0 && !st->needs_upgrade && st->l1_was_hot) \
							slot_idxs[j] = -(int32) (tier + 1U); \
						verify_idxs[n_verify++] = (uint8) j; \
						calico_optimistic_prefetch_block(read_handle, st->blkno); \
					} \
				} \
				for (int k = 0; k < n_next; k++) \
					b2_cands[k] = tier_next[k]; \
				n_cur = n_next; \
			} \
		} \
	} \
	else if (n_hits > 0) \
	{ \
		int			prime_s = Min(n_hits, 3); \
		const float half_q_minus_max = sq->is_l2 ? \
			0.5f * (sq->norm2_q - (float) w_heap[0].distance) : \
			-(float) w_heap[0].distance; \
		for (int k = 0; k < prime_s; k++) \
			HnswDistFilterPrefetchSlotB3(sq, slot_idxs[hit_idxs[k]]); \
		for (int k = 0; k < n_hits; k++) \
		{ \
			int			j = (int) hit_idxs[k]; \
			const ItemPointerData *tid = &unvisited[j].indextid; \
			BlockNumber blkno = ItemPointerGetBlockNumber(tid); \
			OffsetNumber offno = ItemPointerGetOffsetNumber(tid); \
			HnswDistFilterStage1State st; \
			int			res; \
			if (k + 3 < n_hits) \
				HnswDistFilterPrefetchSlotB3(sq, slot_idxs[hit_idxs[k + 3]]); \
			res = TRY_B3_FN(sq, slot_idxs[j], blkno, offno, half_q_minus_max, &st); \
			if (likely(res > 0)) \
			{ \
				st.l1_was_hot = HnswDistFilterCheckAndMarkRef(slot_idxs[j]); \
				st_hits++; \
			} \
			if (res == 1) \
				st_b3++; \
			else if (res == 3) \
			{ \
				st.slot_idx = slot_idxs[j]; \
				st.cand_idx = (uint8) j; \
				st.blkno = blkno; \
				st.offno = offno; \
				if (sq->l1_has_b2) \
				{ \
					st.l2_slot_idx = -1; \
					b2_cands[n_b2++] = st; \
					HnswDistFilterPrefetchSlotB2InL1(sq, slot_idxs[j]); \
				} \
				else \
				{ \
					uint64		kh_l2 = HnswDistFilterL2HashFromL1(key_hashes[j]); \
					uint64		tag_l2 = HnswDistFilterTag64FromHash(kh_l2, 0); \
					int32		sidx_l2 = HnswDistFilterLookupFromHashAvx2(sq, kh_l2, tag_l2); \
					if (sidx_l2 >= 0) \
					{ \
						st.l2_slot_idx = sidx_l2; \
						b2_cands[n_b2++] = st; \
						HnswDistFilterPrefetchSlotL2(sq, sidx_l2, sq->b1_lines); \
					} \
					else \
					{ \
						if (st.l1_was_hot) \
							slot_idxs[j] = -2; \
						verify_idxs[n_verify++] = (uint8) j; \
						calico_optimistic_prefetch_block(read_handle, blkno); \
					} \
				} \
			} \
			else \
			{ \
				if (res == 0) \
					slot_idxs[j] = -1; \
				else if (res == 2) \
					st_sa++; \
				verify_idxs[n_verify++] = (uint8) j; \
				calico_optimistic_prefetch_block(read_handle, blkno); \
			} \
		} \
		for (int k = 0; k < n_b2; k++) \
		{ \
			HnswDistFilterStage1State *st = &b2_cands[k]; \
			int			j = (int) st->cand_idx; \
			int			res = TRY_B2_FN(sq, st, half_q_minus_max); \
			if (res == 1) \
				st_b2++; \
			else if (res == 3) \
			{ \
				if (sq->l1_has_lo2) \
				{ \
					st->l2_slot_idx = st->slot_idx; \
					lo2_cands[n_lo2++] = *st; \
					HnswDistFilterPrefetchSlotLoInL1(sq, st->slot_idx); \
				} \
				else \
				{ \
					uint64		kh_l2 = HnswDistFilterL2HashFromL1(key_hashes[j]); \
					uint64		tag_l2 = HnswDistFilterTag64FromHash(kh_l2, 0); \
					int32		sidx_l2 = HnswDistFilterLookupFromHashAvx2(sq, kh_l2, tag_l2); \
					if (sidx_l2 >= 0) \
					{ \
						st->l2_slot_idx = sidx_l2; \
						lo2_cands[n_lo2++] = *st; \
						HnswDistFilterPrefetchSlotL2(sq, sidx_l2, sq->lo2_lines); \
					} \
					else \
					{ \
						if (st->l1_was_hot) \
							slot_idxs[j] = -2; \
						verify_idxs[n_verify++] = (uint8) j; \
						calico_optimistic_prefetch_block(read_handle, st->blkno); \
					} \
				} \
			} \
			else \
			{ \
				if (res == 0) \
					slot_idxs[j] = sq->l1_has_b2 ? -1 : (st->l1_was_hot ? -2 : slot_idxs[j]); \
				else if (res == 2) \
					st_sa++; \
				verify_idxs[n_verify++] = (uint8) j; \
				calico_optimistic_prefetch_block(read_handle, st->blkno); \
			} \
		} \
		for (int k = 0; k < n_lo2; k++) \
		{ \
			const HnswDistFilterStage1State *st = &lo2_cands[k]; \
			int			j = (int) st->cand_idx; \
			bool		keep = true; \
			bool		eval_ok = TRY_LO_FN(sq, st, half_q_minus_max, &keep); \
			if (!eval_ok) \
				slot_idxs[j] = sq->l1_has_lo2 ? -1 : (st->l1_was_hot ? -2 : slot_idxs[j]); \
			if (!eval_ok || keep) \
			{ \
				verify_idxs[n_verify++] = (uint8) j; \
				calico_optimistic_prefetch_block(read_handle, st->blkno); \
			} \
			else \
				st_lo2++; \
		} \
	} \
	hnsw_dist_filter_stats.candidates += (uint64) unvisitedLength; \
	hnsw_dist_filter_stats.cache_hits += (uint64) st_hits; \
	hnsw_dist_filter_stats.pruned_b3 += (uint64) st_b3; \
	hnsw_dist_filter_stats.pruned_b2 += (uint64) st_b2; \
	hnsw_dist_filter_stats.pruned_lo2 += (uint64) st_lo2; \
	hnsw_dist_filter_stats.strong_accept += (uint64) st_sa; \
	hnsw_dist_filter_stats.full_verified += (uint64) n_verify; \
	if (n_verify > 0) \
		HnswVerifyDistFilteredCandidates(q, ef, lc, m, lm, index, support, \
									 unvisited, unvisitedLength, unvisited_slots, \
									 cand_etups, cand_limits, \
									 queryVec, optVecSize, \
									 optPrefetchBytes, minValidBytes, \
									 buf_blocks, read_handle, doPipe, sq, \
									 async_batch_ptr, slot_idxs, verify_idxs, n_verify, \
									 p0_page, p0_off, p0_level, p0_stage, p0_at_i, p0_buf_id, \
									 c_heap_ptr, clen_ptr, ccap_ptr, c_on_stack_ptr, \
									 w_heap, wlen_ptr); \
	else \
		HnswFinishPipePrefetch(buf_blocks, read_handle, m, lm, unvisitedLength, \
							   p0_page, p0_off, p0_level, p0_stage, p0_at_i, p0_buf_id); \
}

HNSW_DEFINE_DIST_FILTERED_RESIDENT(HnswScoreDiskFastResidentDistFilteredAvx2, HNSW_DIST_FILTER_TARGET_AVX2, HnswDistFilterTryEvalB3Avx2, HnswDistFilterTryEvalB2Avx2, HnswDistFilterTryEvalLoAvx2)
HNSW_DEFINE_DIST_FILTERED_RESIDENT(HnswScoreDiskFastResidentDistFilteredVnni, HNSW_DIST_FILTER_TARGET_VNNI, HnswDistFilterTryEvalB3Vnni, HnswDistFilterTryEvalB2Vnni, HnswDistFilterTryEvalLoVnni)
#endif

static pg_attribute_always_inline void
HnswScoreDiskFastResidentBody(HnswQuery *q, int ef, int lc, int m, int lm,
							  Relation index, HnswSupport *support,
							  const HnswUnvisited *unvisited, int unvisitedLength,
							  const CalicoOptimisticSlot *unvisited_slots,
							  HnswElementTuple *cand_etups, uint16 *cand_limits,
							  bool canOptDistance, const Vector *queryVec,
							  Size optVecSize, Size optPrefetchBytes, Size minValidBytes,
							  const char *buf_blocks, CalicoReadHandle *read_handle,
							  bool doStepPrefetch, bool doPipe,
							  BlockNumber p0_page, OffsetNumber p0_off,
							  uint8 p0_level, int p0_stage, int p0_at_i, uint32 p0_buf_id,
							  HnswFastCand **c_heap_ptr, int *clen_ptr,
							  int *ccap_ptr, bool *c_on_stack_ptr,
							  HnswFastResultCand *w_heap, int *wlen_ptr,
							  bool force_avx_fma)
{
	int			i = 0;

#if defined(VECTOR_NATIVE_AVX_FMA) || defined(USE_DISPATCH)
	if (
#if !defined(VECTOR_NATIVE_AVX_FMA)
		force_avx_fma &&
#endif
		doStepPrefetch && canOptDistance && queryVec != NULL &&
		(optPrefetchBytes > 2048 || queryVec->dim >= HNSW_DIST_FILTER_MIN_DIM) &&
		unvisitedLength >= 4)
	{
		const Vector *cur_vecs[4];
		bool		have_cur = HnswResolveBatchVecs(unvisited, unvisited_slots,
													cand_etups, cand_limits, buf_blocks,
													optPrefetchBytes, minValidBytes,
													0, 4, cur_vecs) &&
			HnswValidateVecHeaders(cand_etups, queryVec, optVecSize, 0, 4);

		while (have_cur && i + 3 < unvisitedLength)
		{
			const Vector *next_vecs[4];
			int			rem_next = unvisitedLength - (i + 4);
			int			next_cnt = Min(4, rem_next);
			bool		have_next = false;
			float		dists[4];

			for (int pk = i + 8; pk < i + 12 && pk < unvisitedLength; pk++)
				HnswPrefetchLinpSlot(buf_blocks, &unvisited_slots[pk],
									 ItemPointerGetOffsetNumber(&unvisited[pk].indextid));

			if (p0_stage == 1 && (i - p0_at_i) >= 2)
			{
				uint64		opt_ver;
				void	   *entry_ptr;

				if (likely(calico_optimistic_lookup_handle_frame(read_handle, p0_page,
																 &opt_ver, &p0_buf_id, &entry_ptr)) &&
					likely(p0_off >= FirstOffsetNumber &&
						   p0_off <= (BLCKSZ - SizeOfPageHeaderData) / sizeof(ItemIdData)))
				{
					__builtin_prefetch(PageGetItemId(CalicoFramePageBase(buf_blocks, p0_buf_id), p0_off), 0, 3);
					p0_stage = 2;
					p0_at_i = i;
				}
				else
					p0_stage = -1;
			}
			else if (p0_stage == 2 && (i - p0_at_i) >= 4)
			{
				HnswPrefetchNextNeighborTuple(buf_blocks, p0_buf_id, p0_off, p0_level, m, lm);
				p0_stage = 3;
			}

			if (next_cnt > 0)
			{
				have_next = HnswResolveBatchVecs(unvisited, unvisited_slots,
												 cand_etups, cand_limits, buf_blocks,
												 optPrefetchBytes, minValidBytes,
												 i + 4, next_cnt, next_vecs);
				if (have_next)
				{
					for (int k = next_cnt; k < 4; k++)
						next_vecs[k] = next_vecs[0];
				}
			}

			HnswComputeX4DistancesAvxFma(support, queryVec->dim, queryVec->x,
										 cur_vecs, next_vecs, have_next, dists);

			for (int k = 0; k < 4; k++)
			{
				int			idx = i + k;
				HnswElementTuple etup = cand_etups[idx];
				double		dist = (double) dists[k];
				bool		alwaysAdd = (*wlen_ptr < ef);
				double		maxDist = alwaysAdd ? 0.0 : w_heap[0].distance;
				bool		should_add = (alwaysAdd || dist < maxDist);
				uint8		level = 0;
				uint8		version = 0;
				ItemPointerData nb;

				ItemPointerSetInvalid(&nb);
				if (should_add)
				{
					level = etup->level;
					version = etup->version;
					nb = etup->neighbortid;
				}

				if (unlikely(!calico_optimistic_validate(unvisited_slots[idx].entry_ptr,
														 unvisited_slots[idx].version)))
				{
					const ItemPointerData *indextid = &unvisited[idx].indextid;
					HnswFastCand cand;

					if (HnswLoadFastCandSlow(ItemPointerGetBlockNumber(indextid),
											 ItemPointerGetOffsetNumber(indextid),
											 q, index, support,
											 canOptDistance, queryVec, optVecSize,
											 maxDist, alwaysAdd, &cand))
					{
						HnswFastCommitCand(&cand, ef, lc,
										   c_heap_ptr, clen_ptr, ccap_ptr, c_on_stack_ptr,
										   w_heap, wlen_ptr);
						if (doPipe &&
							((*c_heap_ptr)[0].neighborPage != p0_page ||
							 (*c_heap_ptr)[0].neighborOffno != p0_off))
						{
							p0_page = (*c_heap_ptr)[0].neighborPage;
							p0_off = (*c_heap_ptr)[0].neighborOffno;
							p0_level = (*c_heap_ptr)[0].level;
							calico_optimistic_prefetch_block(read_handle, p0_page);
							p0_stage = 1;
							p0_at_i = idx;
						}
					}
				}
				else if (should_add && likely(ItemPointerIsValid(&nb)))
				{
					HnswFastCand cand;

					cand.distance = dist;
					cand.blkno = ItemPointerGetBlockNumber(&unvisited[idx].indextid);
					cand.offno = ItemPointerGetOffsetNumber(&unvisited[idx].indextid);
					cand.level = level;
					cand.version = version;
					cand.neighborPage = ItemPointerGetBlockNumber(&nb);
					cand.neighborOffno = ItemPointerGetOffsetNumber(&nb);
					HnswFastCommitCand(&cand, ef, lc,
									   c_heap_ptr, clen_ptr, ccap_ptr, c_on_stack_ptr,
									   w_heap, wlen_ptr);
					if (doPipe &&
						((*c_heap_ptr)[0].neighborPage != p0_page ||
						 (*c_heap_ptr)[0].neighborOffno != p0_off))
					{
						p0_page = (*c_heap_ptr)[0].neighborPage;
						p0_off = (*c_heap_ptr)[0].neighborOffno;
						p0_level = (*c_heap_ptr)[0].level;
						calico_optimistic_prefetch_block(read_handle, p0_page);
						p0_stage = 1;
						p0_at_i = idx;
					}
				}
			}

			i += 4;
			if (have_next && next_cnt == 4)
			{
				cur_vecs[0] = next_vecs[0];
				cur_vecs[1] = next_vecs[1];
				cur_vecs[2] = next_vecs[2];
				cur_vecs[3] = next_vecs[3];
				have_cur = HnswValidateVecHeaders(cand_etups, queryVec, optVecSize, i, 4);
			}
			else
				have_cur = false;
		}
	}
#endif

	for (; i < unvisitedLength; i++)
	{
		const ItemPointerData *indextid = &unvisited[i].indextid;
		BlockNumber blkno = ItemPointerGetBlockNumber(indextid);
		OffsetNumber offno = ItemPointerGetOffsetNumber(indextid);
		HnswFastCand cand;
		bool		accepted = false;
		bool		alwaysAdd = (*wlen_ptr < ef);
		double		maxDist = alwaysAdd ? 0.0 : w_heap[0].distance;

		if (doStepPrefetch && optPrefetchBytes <= 2048 &&
			(queryVec == NULL || queryVec->dim < HNSW_DIST_FILTER_MIN_DIM))
			HnswSteppedPrefetchAdvance(i, unvisitedLength, unvisited, unvisited_slots,
									   cand_etups, cand_limits,
									   optPrefetchBytes, minValidBytes, buf_blocks);

		if (p0_stage == 1 && (i - p0_at_i) >= 3)
		{
			uint64		opt_ver;
			void	   *entry_ptr;

			if (likely(calico_optimistic_lookup_handle_frame(read_handle, p0_page,
															 &opt_ver, &p0_buf_id, &entry_ptr)) &&
				likely(p0_off >= FirstOffsetNumber &&
					   p0_off <= (BLCKSZ - SizeOfPageHeaderData) / sizeof(ItemIdData)))
			{
				__builtin_prefetch(PageGetItemId(CalicoFramePageBase(buf_blocks, p0_buf_id), p0_off), 0, 3);
				p0_stage = 2;
				p0_at_i = i;
			}
			else
				p0_stage = -1;
		}
		else if (p0_stage == 2 && (i - p0_at_i) >= 4)
		{
			HnswPrefetchNextNeighborTuple(buf_blocks, p0_buf_id, p0_off, p0_level, m, lm);
			p0_stage = 3;
		}

		if (canOptDistance &&
			HnswLoadElementOptimisticSlotFastImpl(support, blkno, offno, &unvisited_slots[i],
												  cand_etups[i], buf_blocks,
												  queryVec, optVecSize,
												  maxDist, alwaysAdd,
												  force_avx_fma,
												  &cand, &accepted))
		{
			if (accepted)
			{
				HnswFastCommitCand(&cand, ef, lc,
								   c_heap_ptr, clen_ptr, ccap_ptr, c_on_stack_ptr,
								   w_heap, wlen_ptr);
				if (doPipe &&
					((*c_heap_ptr)[0].neighborPage != p0_page ||
					 (*c_heap_ptr)[0].neighborOffno != p0_off))
				{
					p0_page = (*c_heap_ptr)[0].neighborPage;
					p0_off = (*c_heap_ptr)[0].neighborOffno;
					p0_level = (*c_heap_ptr)[0].level;
					calico_optimistic_prefetch_block(read_handle, p0_page);
					p0_stage = 1;
					p0_at_i = i;
				}
			}
		}
		else if (HnswLoadFastCandSlow(blkno, offno, q, index, support,
									  canOptDistance, queryVec, optVecSize,
									  maxDist, alwaysAdd, &cand))
		{
			HnswFastCommitCand(&cand, ef, lc,
							   c_heap_ptr, clen_ptr, ccap_ptr, c_on_stack_ptr,
							   w_heap, wlen_ptr);
			if (doPipe &&
				((*c_heap_ptr)[0].neighborPage != p0_page ||
				 (*c_heap_ptr)[0].neighborOffno != p0_off))
			{
				p0_page = (*c_heap_ptr)[0].neighborPage;
				p0_off = (*c_heap_ptr)[0].neighborOffno;
				p0_level = (*c_heap_ptr)[0].level;
				calico_optimistic_prefetch_block(read_handle, p0_page);
				p0_stage = 1;
				p0_at_i = i;
			}
		}
	}

	HnswFinishPipePrefetch(buf_blocks, read_handle, m, lm, unvisitedLength,
						   p0_page, p0_off, p0_level, p0_stage, p0_at_i, p0_buf_id);
}

#if !defined(VECTOR_NATIVE_AVX_FMA) && defined(USE_DISPATCH)
static pg_noinline VECTOR_TARGET_AVX_FMA void
HnswScoreDiskFastResidentAvxFma(HnswQuery *q, int ef, int lc, int m, int lm,
								Relation index, HnswSupport *support,
								const HnswUnvisited *unvisited, int unvisitedLength,
								const CalicoOptimisticSlot *unvisited_slots,
								HnswElementTuple *cand_etups, uint16 *cand_limits,
								const Vector *queryVec, Size optVecSize,
								Size optPrefetchBytes, Size minValidBytes,
								const char *buf_blocks, CalicoReadHandle *read_handle,
								bool doStepPrefetch, bool doPipe,
								BlockNumber p0_page, OffsetNumber p0_off,
								uint8 p0_level, int p0_stage, int p0_at_i, uint32 p0_buf_id,
								HnswFastCand **c_heap_ptr, int *clen_ptr,
								int *ccap_ptr, bool *c_on_stack_ptr,
								HnswFastResultCand *w_heap, int *wlen_ptr)
{
	HnswScoreDiskFastResidentBody(q, ef, lc, m, lm, index, support,
								  unvisited, unvisitedLength, unvisited_slots,
								  cand_etups, cand_limits, true, queryVec,
								  optVecSize, optPrefetchBytes, minValidBytes,
								  buf_blocks, read_handle, doStepPrefetch, doPipe,
								  p0_page, p0_off, p0_level, p0_stage, p0_at_i, p0_buf_id,
								  c_heap_ptr, clen_ptr, ccap_ptr, c_on_stack_ptr,
								  w_heap, wlen_ptr, true);
}
#endif

#ifdef HNSW_DIST_FILTER_CAN_AVX2
static pg_noinline void
HnswStepBeamBatchDistFiltered(HnswQuery *q, int ef, int lc, int m, int lm,
							  Relation index, HnswSupport *support, visited_hash *v,
							  int64 *tuples, const Vector *queryVec, Size optVecSize,
							  Size optPrefetchBytes, Size minValidBytes,
							  const char *buf_blocks, CalicoReadHandle *read_handle,
							  bool doPipe, HnswDistFilterQuery *sq,
							  CalicoAsyncBatch **async_batch_ptr,
							  HnswFastCand **c_heap_ptr, int *clen_ptr,
							  int *ccap_ptr, bool *c_on_stack_ptr,
							  HnswFastResultCand *w_heap, int *wlen_ptr)
{
	HnswFastCand c_arr[8];
	BlockNumber nb_blks[8];
	CalicoOptimisticSlot nb_slots[8];
	BlockNumber miss_blks[8];
	HnswUnvisited batch_unvisited[HNSW_MAX_M * 2];
	CalicoOptimisticSlot batch_slots[HNSW_MAX_M * 2];
	HnswElementTuple batch_etups[HNSW_MAX_M * 2];
	uint16		batch_limits[HNSW_MAX_M * 2];
	uint64		batch_key_hashes[HNSW_MAX_M * 2];
	BlockNumber dummy_blks[HNSW_MAX_M * 2];
	uint16		dummy_linps[HNSW_MAX_M * 2];
	int			max_b = Min(8, Max(1, HNSW_BEAM_BATCH_SIZE));
	int			b = 0;
	int			n_miss = 0;
	int			total_u = 0;
	BlockNumber p0_page = InvalidBlockNumber;
	OffsetNumber p0_off = InvalidOffsetNumber;
	uint8		p0_level = 0;
	int			p0_stage = 0;

	c_arr[0] = (*c_heap_ptr)[0];
	(*c_heap_ptr)[0] = (*c_heap_ptr)[--(*clen_ptr)];
	if (*clen_ptr > 0)
		HnswFastHeapSiftDownMin(*c_heap_ptr, *clen_ptr, 0);
	b = 1;

	while (b < max_b && *clen_ptr > 0 && *wlen_ptr >= ef &&
		   (b + 1) * lm <= HNSW_MAX_M * 2)
	{
		HnswFastCand next_c = (*c_heap_ptr)[0];
		double		cutoff = w_heap[0].distance;
		double		slack = cutoff - c_arr[0].distance;

		if (next_c.distance > cutoff)
			break;
		if (slack <= 0.0 ||
			next_c.distance > c_arr[0].distance + HNSW_BEAM_BATCH_SLACK * slack)
			break;

		c_arr[b++] = next_c;
		(*c_heap_ptr)[0] = (*c_heap_ptr)[--(*clen_ptr)];
		if (*clen_ptr > 0)
			HnswFastHeapSiftDownMin(*c_heap_ptr, *clen_ptr, 0);
	}

	for (int k = 0; k < b; k++)
		nb_blks[k] = c_arr[k].neighborPage;

	(void) calico_optimistic_lookup_batch_slots_noprefetch(read_handle, nb_blks, b, nb_slots);
	for (int k = 0; k < b; k++)
	{
		if (!nb_slots[k].resident)
			miss_blks[n_miss++] = nb_blks[k];
	}
	if (n_miss > 0)
	{
		CalicoReadBuffersAsync(RelationGetSmgr(index),
							   index->rd_rel->relpersistence,
							   MAIN_FORKNUM,
							   miss_blks, n_miss);
		(void) calico_optimistic_lookup_batch_slots_noprefetch(read_handle, nb_blks, b, nb_slots);
	}

	for (int k = 0; k < b; k++)
	{
		int			ulen_k = 0;
		const CalicoOptimisticSlot *pre = (nb_slots[k].resident && nb_slots[k].opt_valid)
			? &nb_slots[k] : NULL;

		if (HnswCollectUnvisitedFromNeighborImpl(c_arr[k].neighborPage, c_arr[k].neighborOffno,
												 c_arr[k].level, c_arr[k].version,
												 pre,
												 batch_unvisited + total_u, &ulen_k, v, index, support,
												 m, lm, lc, false,
												 dummy_blks, dummy_linps,
												 false, sq->rel_hash,
												 true, batch_key_hashes + total_u))
			total_u += ulen_k;
	}

	if (tuples != NULL)
		(*tuples) += total_u;

	if (total_u <= 0)
		return;

	if (doPipe && *clen_ptr > 0 &&
		(*wlen_ptr == 0 || (*c_heap_ptr)[0].distance <= w_heap[0].distance))
	{
		p0_page = (*c_heap_ptr)[0].neighborPage;
		p0_off = (*c_heap_ptr)[0].neighborOffno;
		p0_level = (*c_heap_ptr)[0].level;
		calico_optimistic_prefetch_block(read_handle, p0_page);
		p0_stage = 1;
	}

	if (hnsw_dist_filter_cpu_vnni)
		HnswScoreDiskFastResidentDistFilteredVnni(q, ef, lc, m, lm, index, support,
											  batch_unvisited, total_u, batch_slots,
											  batch_etups, batch_limits,
											  queryVec, optVecSize,
											  optPrefetchBytes, minValidBytes,
											  buf_blocks, read_handle, doPipe,
											  sq, async_batch_ptr, batch_key_hashes,
											  p0_page, p0_off, p0_level,
											  p0_stage, -2, 0,
											  c_heap_ptr, clen_ptr, ccap_ptr, c_on_stack_ptr,
											  w_heap, wlen_ptr);
	else
		HnswScoreDiskFastResidentDistFilteredAvx2(q, ef, lc, m, lm, index, support,
											  batch_unvisited, total_u, batch_slots,
											  batch_etups, batch_limits,
											  queryVec, optVecSize,
											  optPrefetchBytes, minValidBytes,
											  buf_blocks, read_handle, doPipe,
											  sq, async_batch_ptr, batch_key_hashes,
											  p0_page, p0_off, p0_level,
											  p0_stage, -2, 0,
											  c_heap_ptr, clen_ptr, ccap_ptr, c_on_stack_ptr,
											  w_heap, wlen_ptr);
}
#endif

#ifdef HNSW_DIST_FILTER_CAN_AVX2
/* ============================================================================
 * Unified MorphCache Layer-0 Search (Approximate Graph Traversal + Final Rerank)
 * ============================================================================ */

typedef struct HnswMorphCacheCand
{
	float		dist_hat;
	float		sigma;
	BlockNumber blkno;
	OffsetNumber offno;
	BlockNumber neighborPage;
	OffsetNumber neighborOffno;
	uint8		level;
	uint8		version;
	uint8		tier;
	bool		is_exact;
}			HnswMorphCacheCand;

typedef struct HnswMorphCacheWorkEntry
{
	float		dist_hat;
	float		sigma;
	BlockNumber blkno;
	OffsetNumber offno;
	BlockNumber neighborPage;
	OffsetNumber neighborOffno;
	uint8		level;
	uint8		version;
	uint8		tier;
	bool		is_exact;
	bool		deleted;
}			HnswMorphCacheWorkEntry;

static inline void
HnswMorphCacheCandSiftUpMin(HnswMorphCacheCand *heap, int idx)
{
	HnswMorphCacheCand item = heap[idx];

	while (idx > 0)
	{
		int			parent = (idx - 1) >> 1;

		if (heap[parent].dist_hat <= item.dist_hat)
			break;
		heap[idx] = heap[parent];
		idx = parent;
	}
	heap[idx] = item;
}

static inline void
HnswMorphCacheCandSiftDownMin(HnswMorphCacheCand *heap, int len, int idx)
{
	HnswMorphCacheCand item = heap[idx];

	for (;;)
	{
		int			left = (idx << 1) + 1;
		int			right = left + 1;
		int			smallest = idx;

		if (left < len && heap[left].dist_hat < item.dist_hat)
			smallest = left;
		if (right < len &&
			heap[right].dist_hat < (smallest == idx ? item.dist_hat : heap[smallest].dist_hat))
			smallest = right;
		if (smallest == idx)
			break;
		heap[idx] = heap[smallest];
		idx = smallest;
	}
	heap[idx] = item;
}

static inline void
HnswMorphCacheWorkSiftUpMax(HnswMorphCacheWorkEntry *heap, int idx)
{
	HnswMorphCacheWorkEntry item = heap[idx];

	while (idx > 0)
	{
		int			parent = (idx - 1) >> 1;

		if (heap[parent].dist_hat >= item.dist_hat)
			break;
		heap[idx] = heap[parent];
		idx = parent;
	}
	heap[idx] = item;
}

static inline void
HnswMorphCacheWorkSiftDownMax(HnswMorphCacheWorkEntry *heap, int len, int idx)
{
	HnswMorphCacheWorkEntry item = heap[idx];

	for (;;)
	{
		int			left = (idx << 1) + 1;
		int			right = left + 1;
		int			largest = idx;

		if (left < len && heap[left].dist_hat > item.dist_hat)
			largest = left;
		if (right < len &&
			heap[right].dist_hat > (largest == idx ? item.dist_hat : heap[largest].dist_hat))
			largest = right;
		if (largest == idx)
			break;
		heap[idx] = heap[largest];
		idx = largest;
	}
	heap[idx] = item;
}

static inline void
HnswMorphCacheCommitCand(const HnswMorphCacheCand *cand, int ef_trav,
				   HnswMorphCacheCand **c_heap_ptr, int *clen_ptr,
				   int *ccap_ptr, bool *c_on_stack_ptr,
				   HnswMorphCacheWorkEntry *w_heap, int *wlen_ptr,
				   float *w_min_est_ptr)
{
	int			clen = *clen_ptr;

	if (unlikely(clen == *ccap_ptr))
	{
		int			newcap = (*ccap_ptr) * 2;

		if (*c_on_stack_ptr)
		{
			HnswMorphCacheCand *nc = palloc_array_checked(HnswMorphCacheCand, newcap);

			memcpy(nc, *c_heap_ptr, sizeof(HnswMorphCacheCand) * (Size) clen);
			*c_heap_ptr = nc;
			*c_on_stack_ptr = false;
		}
		else
			*c_heap_ptr = (HnswMorphCacheCand *) repalloc(*c_heap_ptr,
													sizeof(HnswMorphCacheCand) * (Size) newcap);
		*ccap_ptr = newcap;
	}

	(*c_heap_ptr)[clen] = *cand;
	HnswMorphCacheCandSiftUpMin(*c_heap_ptr, clen);
	*clen_ptr = clen + 1;

	if (*wlen_ptr < ef_trav)
	{
		int			pos = (*wlen_ptr)++;

		w_heap[pos].dist_hat = cand->dist_hat;
		w_heap[pos].sigma = cand->sigma;
		w_heap[pos].blkno = cand->blkno;
		w_heap[pos].offno = cand->offno;
		w_heap[pos].neighborPage = cand->neighborPage;
		w_heap[pos].neighborOffno = cand->neighborOffno;
		w_heap[pos].level = cand->level;
		w_heap[pos].version = cand->version;
		w_heap[pos].tier = cand->tier;
		w_heap[pos].is_exact = cand->is_exact;
		w_heap[pos].deleted = false;
		HnswMorphCacheWorkSiftUpMax(w_heap, pos);
		if (cand->dist_hat < *w_min_est_ptr)
			*w_min_est_ptr = cand->dist_hat;
	}
	else if (cand->dist_hat < w_heap[0].dist_hat)
	{
		w_heap[0].dist_hat = cand->dist_hat;
		w_heap[0].sigma = cand->sigma;
		w_heap[0].blkno = cand->blkno;
		w_heap[0].offno = cand->offno;
		w_heap[0].neighborPage = cand->neighborPage;
		w_heap[0].neighborOffno = cand->neighborOffno;
		w_heap[0].level = cand->level;
		w_heap[0].version = cand->version;
		w_heap[0].tier = cand->tier;
		w_heap[0].is_exact = cand->is_exact;
		w_heap[0].deleted = false;
		HnswMorphCacheWorkSiftDownMax(w_heap, *wlen_ptr, 0);
		if (cand->dist_hat < *w_min_est_ptr)
			*w_min_est_ptr = cand->dist_hat;
	}
}

static inline void
HnswMorphCacheReadBlocksChunked(Relation index, BlockNumber *blocks, int count)
{
	int			off = 0;

	while (off < count)
	{
		int			chunk = Min(count - off, CALICO_ASYNC_BATCH_MAX);

		CalicoReadBuffersAsync(RelationGetSmgr(index),
							   index->rd_rel->relpersistence,
							   MAIN_FORKNUM,
							   blocks + off,
							   chunk);
		off += chunk;
	}
}

/*
 * Zero-I/O opportunistic extraction of layer-0 neighbor TIDs from an already
 * resident page (either the same element page or another resident Calico frame).
 */
static inline bool
HnswMorphCacheTryExtractResidentAdj(const HnswDistFilterQuery *sq,
							  const char *buf_blocks,
							  CalicoReadHandle *read_handle,
							  BlockNumber elem_blkno,
							  uint32 elem_frame_id,
							  void *elem_entry,
							  uint64 elem_ver,
							  BlockNumber nb_page,
							  OffsetNumber nb_off,
							  uint8 level, uint8 version,
							  int m, int lm,
							  uint64 *tids48_out, int *n_tids_out,
							  uint32 *nb_gen32_out)
{
	uint32		frame_id;
	void	   *entry_ptr;
	uint64		opt_ver;
	uint64		nb_gen;
	Page		page;
	Size		start;
	Size		req_size;
	HnswNeighborTuple ntup;
	const ItemPointerData *src_tids;
	int			cnt = 0;

	*n_tids_out = 0;
	*nb_gen32_out = 0;

	if (unlikely(!BlockNumberIsValid(nb_page) || m <= 0 || m > HNSW_MAX_M ||
				 lm <= 0 || lm > HNSW_MAX_M * 2))
		return false;

	if (nb_page == elem_blkno && elem_entry != NULL)
	{
		frame_id = elem_frame_id;
		entry_ptr = elem_entry;
		opt_ver = elem_ver;
	}
	else if (!calico_optimistic_lookup_handle_frame(read_handle, nb_page,
													&opt_ver, &frame_id, &entry_ptr))
	{
		return false;
	}

	nb_gen = HnswDistFilterReadBlkGen(sq->rel_hash, nb_page);
	if (unlikely((nb_gen & UINT64CONST(0xFFFF)) != 0))
		return false;

	page = CalicoFramePageBase(buf_blocks, frame_id);
	start = (Size) level * (Size) m;
	req_size = offsetof(HnswNeighborTupleData, indextids) +
		sizeof(ItemPointerData) * (start + (Size) lm);
	ntup = (HnswNeighborTuple) HnswOptimisticItem(page, nb_off, req_size);
	if (unlikely(ntup == NULL ||
				 ntup->type != HNSW_NEIGHBOR_TUPLE_TYPE ||
				 ntup->version != version ||
				 ntup->count != (level + 2) * m))
		return false;

	src_tids = &ntup->indextids[start];
	for (int i = 0; i < lm; i++)
	{
		ItemPointerData tid;

		memcpy(&tid, &src_tids[i], sizeof(ItemPointerData));
		if (!ItemPointerIsValid(&tid))
			break;
		tids48_out[cnt++] = ((uint64) BlockIdGetBlockNumber(&tid.ip_blkid) << 16) |
			(uint64) tid.ip_posid;
	}

	if (unlikely(!calico_optimistic_validate(entry_ptr, opt_ver) ||
				 HnswDistFilterReadBlkGen(sq->rel_hash, nb_page) != nb_gen))
		return false;

	*n_tids_out = cnt;
	*nb_gen32_out = (uint32) (nb_gen >> 16);
	return (cnt > 0);
}

/*
 * Load layer-0 neighbor TIDs from disk/Calico on an Adj miss in MorphCache.
 */
static pg_noinline bool
HnswMorphCacheReadLayer0Neighbors(const HnswDistFilterQuery *sq,
							Relation index,
							CalicoReadHandle *read_handle,
							const char *buf_blocks,
							BlockNumber nb_page, OffsetNumber nb_off,
							uint8 level, uint8 version,
							int m, int lm,
							uint64 *tids48_out, int *n_tids_out,
							uint32 *nb_gen32_out, bool *nb_gen_valid_out)
{
	uint64		opt_ver = 0;
	uint32		buf_id = 0;
	void	   *entry_ptr = NULL;
	bool		have_frame;
	Buffer		buf;
	Page		page;
	HnswNeighborTuple ntup;
	Size		start;
	int			cnt = 0;
	uint64		nb_gen;

	*n_tids_out = 0;
	*nb_gen32_out = 0;
	*nb_gen_valid_out = false;

	if (unlikely(!BlockNumberIsValid(nb_page) || m <= 0 || m > HNSW_MAX_M ||
				 lm <= 0 || lm > HNSW_MAX_M * 2))
		return false;

	have_frame = calico_optimistic_lookup_handle_frame(read_handle, nb_page,
													   &opt_ver, &buf_id, &entry_ptr);
	if (!have_frame)
	{
		BlockNumber b = nb_page;

		CalicoReadBuffersAsync(RelationGetSmgr(index),
							   index->rd_rel->relpersistence,
							   MAIN_FORKNUM,
							   &b, 1);
		have_frame = calico_optimistic_lookup_handle_frame(read_handle, nb_page,
														   &opt_ver, &buf_id, &entry_ptr);
	}

	if (likely(have_frame))
	{
		nb_gen = HnswDistFilterReadBlkGen(sq->rel_hash, nb_page);
		page = CalicoFramePageBase(buf_blocks, buf_id);
		start = (Size) level * (Size) m;
		ntup = (HnswNeighborTuple) HnswOptimisticItem(
			page, nb_off,
			offsetof(HnswNeighborTupleData, indextids) +
			sizeof(ItemPointerData) * (start + (Size) lm));

		if (likely(ntup != NULL &&
				   ntup->type == HNSW_NEIGHBOR_TUPLE_TYPE &&
				   ntup->version == version &&
				   ntup->count == (level + 2) * m))
		{
			const ItemPointerData *src_tids = &ntup->indextids[start];

			for (int i = 0; i < lm; i++)
			{
				ItemPointerData tid;

				memcpy(&tid, &src_tids[i], sizeof(ItemPointerData));
				if (!ItemPointerIsValid(&tid))
					break;
				tids48_out[cnt++] = ((uint64) BlockIdGetBlockNumber(&tid.ip_blkid) << 16) |
					(uint64) tid.ip_posid;
			}
			if (likely(calico_optimistic_validate(entry_ptr, opt_ver)))
			{
				uint64		nb_gen2 = HnswDistFilterReadBlkGen(sq->rel_hash, nb_page);

				*n_tids_out = cnt;
				if ((nb_gen & UINT64CONST(0xFFFF)) == 0 && nb_gen == nb_gen2)
				{
					*nb_gen32_out = (uint32) (nb_gen >> 16);
					*nb_gen_valid_out = true;
				}
				return true;
			}
		}
		calico_optimistic_neighbor_fallbacks++;
	}

	buf = ReadBuffer(index, nb_page);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);
	ntup = (HnswNeighborTuple) PageGetItem(page, PageGetItemId(page, nb_off));
	if (unlikely(!HnswIsNeighborTuple(ntup) ||
				 ntup->version != version ||
				 ntup->count != (level + 2) * m))
	{
		UnlockReleaseBuffer(buf);
		return false;
	}

	nb_gen = HnswDistFilterReadBlkGen(sq->rel_hash, nb_page);
	start = (Size) level * (Size) m;
	cnt = 0;
	for (int i = 0; i < lm; i++)
	{
		ItemPointerData tid = ntup->indextids[start + i];

		if (!ItemPointerIsValid(&tid))
			break;
		tids48_out[cnt++] = ((uint64) BlockIdGetBlockNumber(&tid.ip_blkid) << 16) |
			(uint64) tid.ip_posid;
	}
	if ((nb_gen & UINT64CONST(0xFFFF)) == 0 &&
		HnswDistFilterReadBlkGen(sq->rel_hash, nb_page) == nb_gen)
	{
		*nb_gen32_out = (uint32) (nb_gen >> 16);
		*nb_gen_valid_out = true;
	}
	UnlockReleaseBuffer(buf);
	*n_tids_out = cnt;
	return true;
}

/*
 * Pinned fallback for loading a single exact element distance + optional
 * MorphCache admission or L2 promotion. Never errors on deleted tuples.
 */
static pg_noinline bool
HnswMorphCacheLoadExactPinned(BlockNumber blkno, OffsetNumber offno,
						HnswQuery *q, Relation index, HnswSupport *support,
						const HnswDistFilterQuery *sq,
						int m, int lm,
						bool admit_miss, bool admit_want_adj,
						uint8 admit_tier, int8 promo_tier,
						double *dist_out,
						BlockNumber *nb_page_out, OffsetNumber *nb_off_out,
						uint8 *level_out, uint8 *version_out,
						bool *deleted_out)
{
	Buffer		buf;
	Page		page;
	HnswElementTuple etup;
	double		dist;
	BlockNumber nb_page;
	OffsetNumber nb_off;
	uint8		level;
	uint8		version;

	*deleted_out = false;
	buf = ReadBuffer(index, blkno);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);
	etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, offno));
	Assert(HnswIsElementTuple(etup));

	if (unlikely(etup->deleted))
	{
		*deleted_out = true;
		UnlockReleaseBuffer(buf);
		return false;
	}

	dist = HnswGetDistance(q->value, PointerGetDatum(&etup->data), support);
	nb_page = ItemPointerGetBlockNumber(&etup->neighbortid);
	nb_off = ItemPointerGetOffsetNumber(&etup->neighbortid);
	level = etup->level;
	version = etup->version;

	if (promo_tier >= 0)
	{
		HnswMorphCacheUpgradeTier(sq, blkno, offno, level, version, nb_page, nb_off,
							etup->data.x, NULL, 0, false, (uint8) promo_tier);
	}
	else if (admit_miss)
	{
		uint64		adj_tids[HNSW_MAX_M * 2];
		int			adj_cnt = 0;
		uint32		nb_gen32 = 0;
		bool		have_adj = false;

		if (admit_want_adj && nb_page == blkno &&
			m > 0 && m <= HNSW_MAX_M && lm > 0 && lm <= HNSW_MAX_M * 2)
		{
			Size		start = (Size) level * (Size) m;
			HnswNeighborTuple ntup = (HnswNeighborTuple) PageGetItem(page, PageGetItemId(page, nb_off));

			if (HnswIsNeighborTuple(ntup) && ntup->version == version &&
				ntup->count == (level + 2) * m)
			{
				uint64		nb_gen = HnswDistFilterReadBlkGen(sq->rel_hash, nb_page);

				for (int i = 0; i < lm; i++)
				{
					ItemPointerData tid = ntup->indextids[start + i];

					if (!ItemPointerIsValid(&tid))
						break;
					adj_tids[adj_cnt++] = ((uint64) BlockIdGetBlockNumber(&tid.ip_blkid) << 16) |
						(uint64) tid.ip_posid;
				}
				if (adj_cnt > 0 && (nb_gen & UINT64CONST(0xFFFF)) == 0)
				{
					nb_gen32 = (uint32) (nb_gen >> 16);
					have_adj = true;
				}
			}
		}

		HnswMorphCacheAdmitVector(sq, blkno, offno, level, version, nb_page, nb_off,
							etup->data.x, NULL, 0, false,
							have_adj ? adj_tids : NULL, adj_cnt,
							nb_gen32, have_adj, admit_tier, false, true);
	}

	UnlockReleaseBuffer(buf);

	*dist_out = dist;
	if (nb_page_out != NULL)
		*nb_page_out = nb_page;
	if (nb_off_out != NULL)
		*nb_off_out = nb_off;
	if (level_out != NULL)
		*level_out = level;
	if (version_out != NULL)
		*version_out = version;
	return true;
}

/*
 * Evaluate a subset of resident/newly-fetched traversal misses using fast X4
 * AVX2 exact distance + adaptive precision MorphCache admission/promotion.
 */
static pg_noinline HNSW_DIST_FILTER_TARGET_AVX2 void
HnswMorphCacheEvalMissSubsetAvx2(HnswQuery *q, int ef_trav, int m, int lm,
						   Relation index, HnswSupport *support,
						   const HnswUnvisited *unvisited,
						   CalicoOptimisticSlot *slots,
						   HnswElementTuple *etups, uint16 *limits,
						   const Vector *queryVec, Size optVecSize,
						   Size optPrefetchBytes, Size minValidBytes,
						   const char *buf_blocks, CalicoReadHandle *read_handle,
						   const HnswDistFilterQuery *sq,
						   bool store_adj_all, bool filter_cold_leaves,
						   bool admit_miss, uint8 leaf_tier, uint8 hub_tier,
						   int8 promo_tier, bool observe_reservoir,
						   const uint8 *sub_idxs, int n_sub,
						   HnswMorphCacheCand **c_heap_ptr, int *clen_ptr,
						   int *ccap_ptr, bool *c_on_stack_ptr,
						   HnswMorphCacheWorkEntry *w_heap, int *wlen_ptr,
						   float *w_min_est_ptr,
						   uint32 *eval_count_out)
{
	static uint32 cold_leaf_ctr = 0;
	int			vi = 0;

	if (n_sub >= 2)
	{
		const Vector *cur_vecs[4];
		int			init_cnt = Min(4, n_sub);
		bool		have_cur = HnswResolveVerifyBatchVecs(unvisited, slots,
														  etups, limits, buf_blocks,
														  optPrefetchBytes, minValidBytes,
														  sub_idxs, 0, init_cnt, cur_vecs) &&
			HnswValidateVerifyHeaders(etups, queryVec, optVecSize, sub_idxs, 0, init_cnt);

		if (have_cur)
		{
			for (int k = init_cnt; k < 4; k++)
				cur_vecs[k] = cur_vecs[0];
		}

		while (have_cur && vi + 1 < n_sub)
		{
			const Vector *next_vecs[4];
			int			cur_cnt = Min(4, n_sub - vi);
			int			rem_next = n_sub - (vi + cur_cnt);
			int			next_cnt = Min(4, rem_next);
			bool		have_next = false;
			float		dists[4];

			if (next_cnt >= 2)
			{
				have_next = HnswResolveVerifyBatchVecs(unvisited, slots,
													   etups, limits, buf_blocks,
													   optPrefetchBytes, minValidBytes,
													   sub_idxs, vi + cur_cnt, next_cnt, next_vecs);
				if (have_next)
				{
					for (int k = next_cnt; k < 4; k++)
						next_vecs[k] = next_vecs[0];
				}
			}

			if (cur_cnt == 2 && !have_next)
				HnswComputeX2DistancesAvxFma(support, queryVec->dim, queryVec->x,
											 cur_vecs, dists);
			else
				HnswComputeX4DistancesAvxFma(support, queryVec->dim, queryVec->x,
											 cur_vecs, next_vecs, have_next, dists);

			for (int k = 0; k < cur_cnt; k++)
			{
				int			idx = sub_idxs[vi + k];
				BlockNumber blkno = ItemPointerGetBlockNumber(&unvisited[idx].indextid);
				OffsetNumber offno = ItemPointerGetOffsetNumber(&unvisited[idx].indextid);
				HnswElementTuple etup = etups[idx];
				float		dist = dists[k];
				uint8		level = etup->level;
				uint8		version = etup->version;
				ItemPointerData nb = etup->neighbortid;
				bool		alwaysAdd = (*wlen_ptr < ef_trav);
				bool		should_add = (alwaysAdd || dist < w_heap[0].dist_hat);

				(*eval_count_out)++;

				if (unlikely(!calico_optimistic_validate(slots[idx].entry_ptr,
														 slots[idx].version)))
				{
					double		sdist = 0.0;
					BlockNumber nb_page = InvalidBlockNumber;
					OffsetNumber nb_off = InvalidOffsetNumber;
					uint8		slevel = 0;
					uint8		sversion = 0;
					bool		deleted = false;

					if (HnswMorphCacheLoadExactPinned(blkno, offno, q, index, support, sq,
												m, lm, admit_miss, store_adj_all,
												hub_tier, promo_tier,
												&sdist, &nb_page, &nb_off,
												&slevel, &sversion, &deleted) &&
						(*wlen_ptr < ef_trav || (float) sdist < w_heap[0].dist_hat) &&
						BlockNumberIsValid(nb_page))
					{
						HnswMorphCacheCand cand;

						cand.dist_hat = (float) sdist;
						cand.sigma = 0.0f;
						cand.blkno = blkno;
						cand.offno = offno;
						cand.neighborPage = nb_page;
						cand.neighborOffno = nb_off;
						cand.level = slevel;
						cand.version = sversion;
						cand.tier = hub_tier;
						cand.is_exact = true;
						HnswMorphCacheCommitCand(&cand, ef_trav, c_heap_ptr, clen_ptr,
										   ccap_ptr, c_on_stack_ptr, w_heap, wlen_ptr,
										   w_min_est_ptr);
					}
				}
				else if (likely(ItemPointerIsValid(&nb)))
				{
					BlockNumber nb_page = ItemPointerGetBlockNumber(&nb);
					OffsetNumber nb_off = ItemPointerGetOffsetNumber(&nb);

					if (promo_tier >= 0)
					{
						HnswMorphCacheUpgradeTier(sq, blkno, offno, level, version,
											nb_page, nb_off,
											etup->data.x,
											slots[idx].entry_ptr, slots[idx].version, true,
											(uint8) promo_tier);
					}
					else if (admit_miss)
					{
						bool		admit_this = should_add || !filter_cold_leaves ||
							((++cold_leaf_ctr & 7U) == 0);

						if (admit_this)
						{
							bool		want_adj = store_adj_all || should_add;
							uint8		admit_tier = should_add ? hub_tier : leaf_tier;
							uint64		adj_tids[HNSW_MAX_M * 2];
							int			adj_cnt = 0;
							uint32		nb_gen32 = 0;
							bool		have_adj = false;

							if (want_adj)
								have_adj = HnswMorphCacheTryExtractResidentAdj(
									sq, buf_blocks, read_handle,
									blkno, slots[idx].frame_id,
									slots[idx].entry_ptr, slots[idx].version,
									nb_page, nb_off, level, version, m, lm,
									adj_tids, &adj_cnt, &nb_gen32);

							HnswMorphCacheAdmitVector(sq, blkno, offno, level, version,
												nb_page, nb_off,
												etup->data.x,
												slots[idx].entry_ptr, slots[idx].version, true,
												have_adj ? adj_tids : NULL, adj_cnt,
												nb_gen32, have_adj,
												admit_tier, false, observe_reservoir);
						}
					}

					if (should_add)
					{
						HnswMorphCacheCand cand;

						cand.dist_hat = dist;
						cand.sigma = 0.0f;
						cand.blkno = blkno;
						cand.offno = offno;
						cand.neighborPage = nb_page;
						cand.neighborOffno = nb_off;
						cand.level = level;
						cand.version = version;
						cand.tier = hub_tier;
						cand.is_exact = true;
						HnswMorphCacheCommitCand(&cand, ef_trav, c_heap_ptr, clen_ptr,
										   ccap_ptr, c_on_stack_ptr, w_heap, wlen_ptr,
										   w_min_est_ptr);
					}
				}
			}

			vi += cur_cnt;
			if (have_next && next_cnt >= 2)
			{
				cur_vecs[0] = next_vecs[0];
				cur_vecs[1] = next_vecs[1];
				cur_vecs[2] = next_vecs[2];
				cur_vecs[3] = next_vecs[3];
				have_cur = HnswValidateVerifyHeaders(etups, queryVec, optVecSize,
													 sub_idxs, vi, next_cnt);
			}
			else
				have_cur = false;
		}
	}

	for (; vi < n_sub; vi++)
	{
		int			idx = sub_idxs[vi];
		BlockNumber blkno = ItemPointerGetBlockNumber(&unvisited[idx].indextid);
		OffsetNumber offno = ItemPointerGetOffsetNumber(&unvisited[idx].indextid);
		HnswFastCand fcand;
		bool		accepted = false;

		(*eval_count_out)++;

		if (HnswLoadElementOptimisticSlotFastImpl(support, blkno, offno, &slots[idx],
												  etups[idx], buf_blocks,
												  queryVec, optVecSize,
												  0.0, true, true,
												  &fcand, &accepted) && accepted)
		{
			bool		should_add = (*wlen_ptr < ef_trav || (float) fcand.distance < w_heap[0].dist_hat);
			HnswElementTuple etup_ins = etups[idx];

			if (promo_tier >= 0 || admit_miss)
			{
				bool		admit_this = (promo_tier >= 0) || should_add || !filter_cold_leaves ||
					((++cold_leaf_ctr & 7U) == 0);

				if (admit_this)
				{
					if (etup_ins == NULL && slots[idx].opt_valid)
						etup_ins = (HnswElementTuple) HnswOptimisticItem(
							CalicoFramePageBase(buf_blocks, slots[idx].frame_id),
							offno, minValidBytes);

					if (etup_ins != NULL)
					{
						if (promo_tier >= 0)
						{
							HnswMorphCacheUpgradeTier(sq, blkno, offno, fcand.level, fcand.version,
												fcand.neighborPage, fcand.neighborOffno,
												etup_ins->data.x,
												slots[idx].entry_ptr, slots[idx].version, true,
												(uint8) promo_tier);
						}
						else
						{
							bool		want_adj = store_adj_all || should_add;
							uint8		admit_tier = should_add ? hub_tier : leaf_tier;
							uint64		adj_tids[HNSW_MAX_M * 2];
							int			adj_cnt = 0;
							uint32		nb_gen32 = 0;
							bool		have_adj = false;

							if (want_adj)
								have_adj = HnswMorphCacheTryExtractResidentAdj(
									sq, buf_blocks, read_handle,
									blkno, slots[idx].frame_id,
									slots[idx].entry_ptr, slots[idx].version,
									fcand.neighborPage, fcand.neighborOffno,
									fcand.level, fcand.version, m, lm,
									adj_tids, &adj_cnt, &nb_gen32);

							HnswMorphCacheAdmitVector(sq, blkno, offno, fcand.level, fcand.version,
												fcand.neighborPage, fcand.neighborOffno,
												etup_ins->data.x,
												slots[idx].entry_ptr, slots[idx].version, true,
												have_adj ? adj_tids : NULL, adj_cnt,
												nb_gen32, have_adj,
												admit_tier, false, observe_reservoir);
						}
					}
				}
			}

			if (should_add && BlockNumberIsValid(fcand.neighborPage))
			{
				HnswMorphCacheCand cand;

				cand.dist_hat = (float) fcand.distance;
				cand.sigma = 0.0f;
				cand.blkno = blkno;
				cand.offno = offno;
				cand.neighborPage = fcand.neighborPage;
				cand.neighborOffno = fcand.neighborOffno;
				cand.level = fcand.level;
				cand.version = fcand.version;
				cand.tier = hub_tier;
				cand.is_exact = true;
				HnswMorphCacheCommitCand(&cand, ef_trav, c_heap_ptr, clen_ptr,
								   ccap_ptr, c_on_stack_ptr, w_heap, wlen_ptr,
								   w_min_est_ptr);
			}
		}
		else
		{
			double		sdist = 0.0;
			BlockNumber nb_page = InvalidBlockNumber;
			OffsetNumber nb_off = InvalidOffsetNumber;
			uint8		slevel = 0;
			uint8		sversion = 0;
			bool		deleted = false;

			if (HnswMorphCacheLoadExactPinned(blkno, offno, q, index, support, sq,
										m, lm, admit_miss, store_adj_all,
										hub_tier, promo_tier,
										&sdist, &nb_page, &nb_off,
										&slevel, &sversion, &deleted) &&
				(*wlen_ptr < ef_trav || (float) sdist < w_heap[0].dist_hat) &&
				BlockNumberIsValid(nb_page))
			{
				HnswMorphCacheCand cand;

				cand.dist_hat = (float) sdist;
				cand.sigma = 0.0f;
				cand.blkno = blkno;
				cand.offno = offno;
				cand.neighborPage = nb_page;
				cand.neighborOffno = nb_off;
				cand.level = slevel;
				cand.version = sversion;
				cand.tier = hub_tier;
				cand.is_exact = true;
				HnswMorphCacheCommitCand(&cand, ef_trav, c_heap_ptr, clen_ptr,
								   ccap_ptr, c_on_stack_ptr, w_heap, wlen_ptr,
								   w_min_est_ptr);
			}
		}
	}
}

/*
 * Batch-verify a set of HnswMorphCacheWorkEntry indices (used by both pivot
 * verification and final reranking). Uses ONE CalicoReadBuffersAsync batch +
 * X4 AVX2 distances + optional free piggyback L1 -> L2 promotion.
 */
static pg_noinline HNSW_DIST_FILTER_TARGET_AVX2 void
HnswMorphCacheVerifyWorkBatchAvx2(HnswQuery *q, Relation index, HnswSupport *support,
							const Vector *queryVec, Size optVecSize,
							Size optPrefetchBytes, Size minValidBytes,
							const char *buf_blocks, CalicoReadHandle *read_handle,
							const HnswDistFilterQuery *sq,
							int m, int lm, int8 promo_tier, bool promo_error_gated,
							HnswMorphCacheWorkEntry *work, const int *idxs, int n,
							uint32 *io_blks_out, uint32 *io_us_out)
{
	BlockNumber blks[128];
	uint16		linps[128];
	CalicoOptimisticSlot slots[128];
	BlockNumber miss_blks[128];
	int			n_miss = 0;
	int			processed = 0;

	while (processed < n)
	{
		int			batch_n = Min(n - processed, (int) lengthof(blks));
		const int  *b_idxs = idxs + processed;
		HnswUnvisited tmp_u[128];
		HnswElementTuple tmp_etups[128];
		uint16		tmp_limits[128];
		uint8		seq_idxs[128];
		int			vi = 0;

		n_miss = 0;
		for (int k = 0; k < batch_n; k++)
		{
			const HnswMorphCacheWorkEntry *we = &work[b_idxs[k]];

			blks[k] = we->blkno;
			linps[k] = likely(we->offno >= FirstOffsetNumber &&
							  we->offno <= (BLCKSZ - SizeOfPageHeaderData) / sizeof(ItemIdData))
				? (uint16) (offsetof(PageHeaderData, pd_linp) + (we->offno - 1) * sizeof(ItemIdData))
				: 0;
			ItemPointerSet(&tmp_u[k].indextid, we->blkno, we->offno);
			tmp_etups[k] = NULL;
			tmp_limits[k] = 0;
			seq_idxs[k] = (uint8) k;
			calico_optimistic_prefetch_block(read_handle, we->blkno);
		}

		(void) calico_optimistic_lookup_batch_slots_noprefetch_linp(
			read_handle, blks, batch_n, slots, linps);

		for (int k = 0; k < batch_n; k++)
		{
			if (!slots[k].resident)
				miss_blks[n_miss++] = blks[k];
		}

		if (n_miss > 0)
		{
			instr_time	t0, t1;

			INSTR_TIME_SET_CURRENT(t0);
			HnswMorphCacheReadBlocksChunked(index, miss_blks, n_miss);
			INSTR_TIME_SET_CURRENT(t1);
			INSTR_TIME_SUBTRACT(t1, t0);
			if (io_blks_out != NULL)
				*io_blks_out += (uint32) n_miss;
			if (io_us_out != NULL)
				*io_us_out += (uint32) INSTR_TIME_GET_MICROSEC(t1);
			(void) calico_optimistic_lookup_batch_slots_noprefetch_linp(
				read_handle, blks, batch_n, slots, linps);
		}

		if (batch_n >= 2)
		{
			const Vector *cur_vecs[4];
			int			init_cnt = Min(4, batch_n);
			bool		have_cur = HnswResolveVerifyBatchVecs(tmp_u, slots,
															  tmp_etups, tmp_limits, buf_blocks,
															  optPrefetchBytes, minValidBytes,
															  seq_idxs, 0, init_cnt, cur_vecs) &&
				HnswValidateVerifyHeaders(tmp_etups, queryVec, optVecSize, seq_idxs, 0, init_cnt);

			if (have_cur)
			{
				for (int k = init_cnt; k < 4; k++)
					cur_vecs[k] = cur_vecs[0];
			}

			while (have_cur && vi + 1 < batch_n)
			{
				const Vector *next_vecs[4];
				int			cur_cnt = Min(4, batch_n - vi);
				int			rem_next = batch_n - (vi + cur_cnt);
				int			next_cnt = Min(4, rem_next);
				bool		have_next = false;
				float		dists[4];

				if (next_cnt >= 2)
				{
					have_next = HnswResolveVerifyBatchVecs(tmp_u, slots,
														   tmp_etups, tmp_limits, buf_blocks,
														   optPrefetchBytes, minValidBytes,
														   seq_idxs, vi + cur_cnt, next_cnt, next_vecs);
					if (have_next)
					{
						for (int k = next_cnt; k < 4; k++)
							next_vecs[k] = next_vecs[0];
					}
				}

				if (cur_cnt == 2 && !have_next)
					HnswComputeX2DistancesAvxFma(support, queryVec->dim, queryVec->x,
												 cur_vecs, dists);
				else
					HnswComputeX4DistancesAvxFma(support, queryVec->dim, queryVec->x,
												 cur_vecs, next_vecs, have_next, dists);

				for (int k = 0; k < cur_cnt; k++)
				{
					int			j = vi + k;
					HnswMorphCacheWorkEntry *we = &work[b_idxs[j]];
					HnswElementTuple etup = tmp_etups[j];
					uint8		level = etup->level;
					uint8		version = etup->version;
					ItemPointerData nb = etup->neighbortid;

					if (likely(calico_optimistic_validate(slots[j].entry_ptr, slots[j].version)))
					{
						float		approx_dist = we->dist_hat;
						float		approx_sig = we->sigma;
						uint8		orig_tier = we->tier;

						we->dist_hat = dists[k];
						we->sigma = 0.0f;
						we->is_exact = true;
						we->deleted = false;
						if (promo_tier >= 0 && orig_tier < (uint8) promo_tier && ItemPointerIsValid(&nb))
						{
							bool		do_promo = true;

							if (promo_error_gated)
							{
								float		err = fabsf(dists[k] - approx_dist);

								do_promo = (b_idxs[j] == 0) ||
									(approx_sig > 0.0f && err > 1.25f * approx_sig);
							}
							if (do_promo)
							{
								HnswMorphCacheUpgradeTier(sq, we->blkno, we->offno, level, version,
													ItemPointerGetBlockNumber(&nb),
													ItemPointerGetOffsetNumber(&nb),
													etup->data.x,
													slots[j].entry_ptr, slots[j].version, true,
													(uint8) promo_tier);
								we->tier = (uint8) promo_tier;
							}
						}
					}
					else
					{
						double		sdist = 0.0;
						bool		deleted = false;
						int8		pin_promo = (promo_tier >= 0 && we->tier < (uint8) promo_tier && !promo_error_gated)
							? promo_tier : -1;

						if (HnswMorphCacheLoadExactPinned(we->blkno, we->offno, q, index, support, sq,
													m, lm, false, false, HNSW_MORPHCACHE_TIER_L1, pin_promo,
													&sdist, NULL, NULL, NULL, NULL, &deleted))
						{
							we->dist_hat = (float) sdist;
							we->sigma = 0.0f;
							we->is_exact = true;
							we->deleted = false;
						}
						else
						{
							we->deleted = deleted;
							we->is_exact = true;
						}
					}
				}

				vi += cur_cnt;
				if (have_next && next_cnt >= 2)
				{
					cur_vecs[0] = next_vecs[0];
					cur_vecs[1] = next_vecs[1];
					cur_vecs[2] = next_vecs[2];
					cur_vecs[3] = next_vecs[3];
					have_cur = HnswValidateVerifyHeaders(tmp_etups, queryVec, optVecSize,
														 seq_idxs, vi, next_cnt);
				}
				else
					have_cur = false;
			}
		}

		for (; vi < batch_n; vi++)
		{
			HnswMorphCacheWorkEntry *we = &work[b_idxs[vi]];
			HnswFastCand fcand;
			bool		accepted = false;

			if (HnswLoadElementOptimisticSlotFastImpl(support, we->blkno, we->offno,
													  &slots[vi], tmp_etups[vi], buf_blocks,
													  queryVec, optVecSize,
													  0.0, true, true,
													  &fcand, &accepted) && accepted)
			{
				float		approx_dist = we->dist_hat;
				float		approx_sig = we->sigma;
				uint8		orig_tier = we->tier;

				we->dist_hat = (float) fcand.distance;
				we->sigma = 0.0f;
				we->is_exact = true;
				we->deleted = false;
				if (promo_tier >= 0 && orig_tier < (uint8) promo_tier)
				{
					bool		do_promo = true;

					if (promo_error_gated)
					{
						float		err = fabsf((float) fcand.distance - approx_dist);

						do_promo = (b_idxs[vi] == 0) ||
							(approx_sig > 0.0f && err > 1.25f * approx_sig);
					}
					if (do_promo)
					{
						HnswElementTuple etup_ins = tmp_etups[vi];

						if (etup_ins == NULL && slots[vi].opt_valid)
							etup_ins = (HnswElementTuple) HnswOptimisticItem(
								CalicoFramePageBase(buf_blocks, slots[vi].frame_id),
								we->offno, minValidBytes);
						if (etup_ins != NULL)
						{
							HnswMorphCacheUpgradeTier(sq, we->blkno, we->offno,
												fcand.level, fcand.version,
												fcand.neighborPage, fcand.neighborOffno,
												etup_ins->data.x,
												slots[vi].entry_ptr, slots[vi].version, true,
												(uint8) promo_tier);
							we->tier = (uint8) promo_tier;
						}
					}
				}
			}
			else
			{
				double		sdist = 0.0;
				bool		deleted = false;
				int8		pin_promo = (promo_tier >= 0 && we->tier < (uint8) promo_tier && !promo_error_gated)
					? promo_tier : -1;

				if (HnswMorphCacheLoadExactPinned(we->blkno, we->offno, q, index, support, sq,
											m, lm, false, false, HNSW_MORPHCACHE_TIER_L1, pin_promo,
											&sdist, NULL, NULL, NULL, NULL, &deleted))
				{
					we->dist_hat = (float) sdist;
					we->sigma = 0.0f;
					we->is_exact = true;
					we->deleted = false;
				}
				else
				{
					we->deleted = deleted;
					we->is_exact = true;
				}
			}
		}

		processed += batch_n;
	}
}

static int
HnswMorphCacheCmpWorkAsc(const void *a, const void *b)
{
	const HnswMorphCacheWorkEntry *wa = (const HnswMorphCacheWorkEntry *) a;
	const HnswMorphCacheWorkEntry *wb = (const HnswMorphCacheWorkEntry *) b;

	if (wa->deleted != wb->deleted)
		return wa->deleted ? 1 : -1;
	if (wa->dist_hat < wb->dist_hat)
		return -1;
	if (wa->dist_hat > wb->dist_hat)
		return 1;
	return 0;
}

static pg_noinline bool
HnswSearchLayerMorphCacheBody(char *base, HnswQuery *q, List *ep,
							  const HnswFastCand *single_ep,
							  int ef, Relation index, HnswSupport *support, int m,
							  visited_hash *v, bool initVisited, int64 *tuples,
							  const Vector *queryVec, Size optVecSize,
							  Size optPrefetchBytes, Size minValidBytes,
							  const char *buf_blocks, CalicoReadHandle *read_handle,
							  HnswFastResultCand *w_heap_out, int *wlen_out)
{
	HnswDistFilterQuery sq;
	HnswMorphCacheCtrl *ctrl = hnsw_morphcache_ctrl;
	int			lm = HnswGetLayerM(m, 0);
	int			ef_trav = (ef < 32) ? Min(ef + 16, 48) : ef;
	HnswMorphCacheCand c_stack[256];
	HnswMorphCacheWorkEntry w_stack[128];
	HnswMorphCacheCand *c_heap = c_stack;
	HnswMorphCacheWorkEntry *w_heap;
	int			clen = 0;
	int			ccap = lengthof(c_stack);
	bool		c_on_stack = true;
	int			wlen = 0;
	bool		w_on_stack;
	CalicoAsyncBatch *async_batch = NULL;
	uint64		tids48[256];
	uint32		v_buckets[256];
	HnswUnvisited unvisited[256];
	BlockNumber u_blknos[256];
	OffsetNumber u_offnos[256];
	uint64		key_hashes[256];
	HnswMorphCacheDirHit dir_hits[256];
	CalicoOptimisticSlot miss_slots[256];
	HnswElementTuple miss_etups[256];
	uint16		miss_limits[256];
	uint8		code_copy[8][HNSW_MORPHCACHE_MAX_REC_BYTES];
	uint32		ewma_q16;
	bool		ring_wrapped;
	bool		mark_hits;
	bool		subbit_ok;
	bool		q25_ok;
	bool		store_adj_all;
	bool		filter_cold_leaves;
	bool		rerank_promo_gated;
	uint8		leaf_tier;
	uint8		hub_tier;
	int8		rerank_promo_tier;
	int			cur_max_b;
	uint32		q_io_hops = 0;
	uint32		q_hops = 0;
	uint32		q_hop_ios = 0;
	uint32		q_hop_io_us = 0;
	uint32		q_rerank_ios = 0;
	uint32		q_rerank_io_us = 0;
	uint32		active_top_bytes = 0;
	uint32		pref_code_bytes;
	float		w_min_est = FLT_MAX;
	uint32		q_code_probes = 0;
	uint32		q_code_hits = 0;
	uint32		q_adj_probes = 0;
	uint32		q_adj_hits = 0;
	uint32		q_trav_misses = 0;
	uint32		q_l2_evals = 0;
	uint32		q_subbit_evals = 0;
	uint32		q_pivot_verified = 0;
	uint32		q_rerank_verified = 0;
	HnswMorphCacheQueryCostSample cost_sample;

	memset(&cost_sample, 0, sizeof(cost_sample));

	HnswSpectralPrepareQueryForRing(&sq,
									index->rd_locator.dbOid,
									index->rd_locator.relNumber,
									(support->vectorDistance == HNSW_VECTOR_DISTANCE_L2),
									support->isHalfvec,
									queryVec);
	if (!sq.active)
		return false;

	{
		const HnswSpectralQueryEpoch *curr_qp = &sq.sp_epochs[sq.sp_curr_epoch % HNSW_SPECTRAL_MAX_EPOCHS];

		if (curr_qp->valid && curr_qp->epoch == sq.sp_curr_epoch && curr_qp->r_active)
			active_top_bytes = HnswSpectralTopBytes(curr_qp->num_pca_blocks, curr_qp->block0_i8);
	}

	ewma_q16 = pg_atomic_read_u32(&ctrl->ewma_code_hit_q16);
	ring_wrapped = (pg_atomic_read_u32(&ctrl->ring_wrapped) != 0);
	subbit_ok = ((((int) sq.dim + 127) >> 7) >= 4);
	q25_ok = ((((int) sq.dim + 127) >> 7) >= 6);
	(void) q25_ok;

	/*
	 * Adaptive Precision Tiering driven by the stateless noise-vs-gap policy:
	 *   - Free headroom (< 75% full, unwrapped): L1 (or direct L2 when dim <= 384
	 *     or plenty of headroom)
	 *   - Under memory pressure (>= 75% full or wrapped): follow ctrl->target_tier
	 *     (t_safe), dropping cold leaves to min_tier when CodeHit < 98%.
	 */
	{
		uint64		qcnt = pg_atomic_read_u64(&ctrl->queries_completed);
		uint64		cur_head = pg_atomic_read_u64(&ctrl->head_off);
		uint8		min_tier = HnswMorphCacheMinTier((int) sq.dim);
		uint8		ctrl_target = HnswMorphCacheClampTier((int) sq.dim,
														  (uint8) pg_atomic_read_u32(&ctrl->target_tier));
		uint64		usable_cap = (ctrl->ring_cap > ctrl->guard_bytes)
			? (ctrl->ring_cap - ctrl->guard_bytes) : ctrl->ring_cap;
		bool		under_pressure = (ring_wrapped ||
									  (usable_cap > 0 && cur_head >= (usable_cap >> 1)));
		bool		code_pressure = (ring_wrapped && ewma_q16 > 0U && ewma_q16 < 64225U);

		/* Skip CLOCK hit-bit atomic CAS while < 50% full (in-memory zero-RMW fast path) */
		mark_hits = (ring_wrapped || cur_head >= (ctrl->ring_cap >> 1));

		if (!under_pressure)
		{
			if (!ring_wrapped && sq.dim <= 384U && cur_head < (ctrl->ring_cap >> 1))
			{
				leaf_tier = HNSW_MORPHCACHE_TIER_L2;
				hub_tier = HNSW_MORPHCACHE_TIER_L2;
			}
			else
			{
				leaf_tier = HNSW_MORPHCACHE_TIER_L1;
				hub_tier = HNSW_MORPHCACHE_TIER_L1;
			}
		}
		else if (code_pressure)
		{
			leaf_tier = min_tier;
			hub_tier = min_tier;
		}
		else
		{
			uint8		t_eff = Max(ctrl_target, min_tier);

			leaf_tier = t_eff;
			hub_tier = t_eff;
		}

		store_adj_all = (!ring_wrapped || !code_pressure);
		filter_cold_leaves = (!subbit_ok && ring_wrapped && ewma_q16 < (uint32) (0.85 * 65536.0));
		/* Adaptive per-query frontier batching: stay at 1 in DRAM, escalate to 4-8 on NVMe misses */
		if (ewma_q16 < (uint32) (0.88 * 65536.0))
			cur_max_b = 8;
		else if (ewma_q16 < (uint32) (0.98 * 65536.0))
			cur_max_b = 4;
		else
			cur_max_b = 1;

		if (qcnt >= 32ULL && !under_pressure && cur_head < (ctrl->ring_cap >> 1))
		{
			rerank_promo_tier = (int8) HNSW_MORPHCACHE_TIER_L2;
			rerank_promo_gated = (sq.dim > 384U);
		}
		else if (subbit_ok && under_pressure && leaf_tier < HNSW_MORPHCACHE_TIER_L1)
		{
			rerank_promo_tier = (int8) (leaf_tier + 1U);
			/* Error-gate Q50->L1 promotions under tight RAM so only high-error top-k winners upgrade */
			rerank_promo_gated = code_pressure;
		}
		else
		{
			rerank_promo_tier = -1;
			rerank_promo_gated = false;
		}
	}
	pref_code_bytes = (uint32) sizeof(HnswMorphCacheRecHdr) + 4U +
		active_top_bytes +
		HnswMorphCacheTierResBytes((int) sq.dim, HNSW_MORPHCACHE_TIER_L1);

	if (likely(ef_trav <= (int) lengthof(w_stack)))
	{
		w_heap = w_stack;
		w_on_stack = true;
	}
	else
	{
		w_heap = palloc_array_checked(HnswMorphCacheWorkEntry, ef_trav);
		w_on_stack = false;
	}

	if (likely(single_ep != NULL))
	{
		HnswMorphCacheCand ep_c;

		if (initVisited)
		{
			(void) hnsw_fast_visited_insert(&v->tids, single_ep->blkno, single_ep->offno);
			if (tuples != NULL)
				(*tuples)++;
		}
		ep_c.dist_hat = (float) single_ep->distance;
		ep_c.sigma = 0.0f;
		ep_c.blkno = single_ep->blkno;
		ep_c.offno = single_ep->offno;
		ep_c.neighborPage = single_ep->neighborPage;
		ep_c.neighborOffno = single_ep->neighborOffno;
		ep_c.level = single_ep->level;
		ep_c.version = single_ep->version;
		ep_c.tier = HNSW_MORPHCACHE_TIER_L2;
		ep_c.is_exact = true;
		HnswMorphCacheCommitCand(&ep_c, ef_trav, &c_heap, &clen, &ccap, &c_on_stack,
						   w_heap, &wlen, &w_min_est);
	}
	else
	{
		ListCell   *lc2;

		foreach(lc2, ep)
		{
			HnswSearchCandidate *sc = (HnswSearchCandidate *) lfirst(lc2);
			HnswElement ep_el = HnswPtrAccess(base, sc->element);
			HnswMorphCacheCand ep_c;

			if (initVisited)
			{
				(void) hnsw_fast_visited_insert(&v->tids, ep_el->blkno, ep_el->offno);
				if (tuples != NULL)
					(*tuples)++;
			}
			ep_c.dist_hat = (float) sc->distance;
			ep_c.sigma = 0.0f;
			ep_c.blkno = ep_el->blkno;
			ep_c.offno = ep_el->offno;
			ep_c.neighborPage = ep_el->neighborPage;
			ep_c.neighborOffno = ep_el->neighborOffno;
			ep_c.level = ep_el->level;
			ep_c.version = ep_el->version;
			ep_c.tier = HNSW_MORPHCACHE_TIER_L2;
			ep_c.is_exact = true;
			HnswMorphCacheCommitCand(&ep_c, ef_trav, &c_heap, &clen, &ccap, &c_on_stack,
							   w_heap, &wlen, &w_min_est);
		}
	}

	while (clen > 0)
	{
		HnswMorphCacheCand c_arr[8];
		int			b = 0;
		int			n_tids = 0;
		int			ulen = 0;

		if (wlen >= ef_trav)
		{
			float		stop_slack;

			if (sq.dim <= 384U)
				stop_slack = (q_l2_evals > 0 && (q_l2_evals << 1) >= q_code_hits) ? 0.25f : 0.55f;
			else if (q_subbit_evals > 0)
				stop_slack = 0.25f;
			else if (q_l2_evals > 0 && (q_l2_evals << 1) >= q_code_hits)
				stop_slack = 0.05f;
			else
				stop_slack = 0.20f;

			if ((c_heap[0].dist_hat - stop_slack * c_heap[0].sigma) >
				(w_heap[0].dist_hat + stop_slack * w_heap[0].sigma))
			{
				break;
			}
		}

		/* Pop 1 node in DRAM, or up to 4-8 frontier nodes when hitting NVMe for deep io_uring MLP */
		c_arr[0] = c_heap[0];
		c_heap[0] = c_heap[--clen];
		if (clen > 0)
			HnswMorphCacheCandSiftDownMin(c_heap, clen, 0);
		b = 1;

		while (b < cur_max_b && clen > 0 && wlen >= Min(ef_trav, 16) &&
			   (b + 1) * lm <= (int) lengthof(tids48))
		{
			HnswMorphCacheCand next_c = c_heap[0];
			float		cutoff = w_heap[0].dist_hat;

			if (wlen >= ef_trav)
			{
				float		slack = cutoff - c_arr[0].dist_hat;

				if (next_c.dist_hat > cutoff)
					break;
				if (slack <= 0.0f || next_c.dist_hat > c_arr[0].dist_hat + 0.95f * slack)
					break;
			}
			else if (next_c.dist_hat > cutoff)
			{
				break;
			}

			c_arr[b++] = next_c;
			c_heap[0] = c_heap[--clen];
			if (clen > 0)
				HnswMorphCacheCandSiftDownMin(c_heap, clen, 0);
		}
		q_hops += (uint32) b;

		/* Step 1: Load layer-0 neighbor lists across popped batch (batched io_uring on Adj misses) */
		{
			int			adj_res_arr[8];
			uint32		code_copy_bytes[8];
			int			miss_k[8];
			BlockNumber miss_nb_blks[8];
			CalicoOptimisticSlot miss_nb_slots[8];
			BlockNumber fetch_nb_blks[8];
			int			n_adj_miss = 0;
			int			n_fetch_nb = 0;

			for (int k = 0; k < b; k++)
			{
				int			nt_k = 0;

				q_adj_probes++;
				code_copy_bytes[k] = 0;
				adj_res_arr[k] = HnswMorphCacheLookupAdjOnPop(&sq, c_arr[k].blkno, c_arr[k].offno,
														mark_hits,
														tids48 + n_tids, &nt_k,
														code_copy[k], &code_copy_bytes[k], NULL);
				if (adj_res_arr[k] == 1)
				{
					q_adj_hits++;
					n_tids += nt_k;
				}
				else
				{
					miss_k[n_adj_miss] = k;
					miss_nb_blks[n_adj_miss] = c_arr[k].neighborPage;
					n_adj_miss++;
				}
			}

			if (n_adj_miss > 0)
			{
				(void) calico_optimistic_lookup_batch_slots_noprefetch(
					read_handle, miss_nb_blks, n_adj_miss, miss_nb_slots);
				for (int m_i = 0; m_i < n_adj_miss; m_i++)
				{
					if (!miss_nb_slots[m_i].resident && BlockNumberIsValid(miss_nb_blks[m_i]))
						fetch_nb_blks[n_fetch_nb++] = miss_nb_blks[m_i];
				}
				if (n_fetch_nb > 0)
				{
					instr_time	t0, t1;

					q_io_hops++;
					if (q_io_hops >= 2U)
						cur_max_b = 8;
					else if (cur_max_b < 4)
						cur_max_b = 4;
					INSTR_TIME_SET_CURRENT(t0);
					CalicoReadBuffersAsync(RelationGetSmgr(index),
										   index->rd_rel->relpersistence,
										   MAIN_FORKNUM,
										   fetch_nb_blks, n_fetch_nb);
					INSTR_TIME_SET_CURRENT(t1);
					INSTR_TIME_SUBTRACT(t1, t0);
					q_hop_ios += (uint32) n_fetch_nb;
					q_hop_io_us += (uint32) INSTR_TIME_GET_MICROSEC(t1);
				}

				for (int m_i = 0; m_i < n_adj_miss; m_i++)
				{
					int			k = miss_k[m_i];
					int			nt_k = 0;
					uint32		nb_gen32 = 0;
					bool		nb_gen_valid = false;

					if (!HnswMorphCacheReadLayer0Neighbors(&sq, index, read_handle, buf_blocks,
													 c_arr[k].neighborPage, c_arr[k].neighborOffno,
													 c_arr[k].level, c_arr[k].version, m, lm,
													 tids48 + n_tids, &nt_k,
													 &nb_gen32, &nb_gen_valid))
						continue;

					if (nb_gen_valid && nt_k > 0)
					{
						if (adj_res_arr[k] == 0 && code_copy_bytes[k] > 0)
						{
							/* Zero vector I/O: attach compressed Adj onto cached Code copy */
							HnswMorphCacheUpgradeAdjFromCopy(&sq, code_copy[k], code_copy_bytes[k],
													   tids48 + n_tids, nt_k, nb_gen32);
						}
						else if (adj_res_arr[k] == -1)
						{
							uint64		e_ver = 0;
							uint32		e_fid = 0;
							void	   *e_ptr = NULL;

							if (calico_optimistic_lookup_handle_frame(read_handle, c_arr[k].blkno,
																	  &e_ver, &e_fid, &e_ptr))
							{
								HnswElementTuple et = (HnswElementTuple) HnswOptimisticItem(
									CalicoFramePageBase(buf_blocks, e_fid), c_arr[k].offno, minValidBytes);

								if (et != NULL && !et->deleted && HnswIsElementTuple(et))
									HnswMorphCacheAdmitVector(&sq, c_arr[k].blkno, c_arr[k].offno,
														c_arr[k].level, c_arr[k].version,
														c_arr[k].neighborPage, c_arr[k].neighborOffno,
														et->data.x, e_ptr, e_ver, true,
														tids48 + n_tids, nt_k, nb_gen32, true,
														hub_tier, true, true);
							}
						}
					}

					n_tids += nt_k;
				}
			}
		}

		if (n_tids <= 0)
			continue;

		/* Step 2: Visited filtering + HashDir prefetch */
		{
			HnswFastVisited *fv = &v->tids;
			uint32	   *slots32;
			uint64	   *slots64;
			uint32		mask;
			int			i = 0;

			if (unlikely(fv->count + n_tids > fv->grow_at))
				hnsw_fast_visited_grow(fv, (uint32) n_tids);

			slots32 = fv->slots32;
			slots64 = fv->slots;
			mask = fv->mask;

			for (int k = 0; k < n_tids; k++)
			{
				uint32		pos = hnsw_hash_tid48(tids48[k]) & mask;

				v_buckets[k] = pos;
				__builtin_prefetch(slots32 != NULL ? (const void *) &slots32[pos]
								   : (const void *) &slots64[pos], 0, 3);
			}

			if (likely(slots32 != NULL))
			{
				uint32		gen32 = fv->gen;

				for (; i < n_tids; i++)
				{
					uint64		tid48 = tids48[i];
					uint32		blkno = (uint32) (tid48 >> 16);
					uint32		offno = (uint32) (tid48 & 0xFFFFU);
					uint32		target32;
					uint32		pos = v_buckets[i];
					bool		found = false;

					if (unlikely(!hnsw_visited32_fits(blkno, offno)))
					{
						hnsw_fast_visited_promote_u64(fv);
						slots64 = fv->slots;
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
					{
						uint64		kh = HnswDistFilterKeyHashFromTid48(sq.rel_hash, tid48);

						ItemPointerSet(&unvisited[ulen].indextid, blkno, (OffsetNumber) offno);
						u_blknos[ulen] = blkno;
						u_offnos[ulen] = (OffsetNumber) offno;
						key_hashes[ulen] = kh;
						HnswMorphCachePrefetchDirFromHash(kh);
						ulen++;
					}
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
					uint32		pos = v_buckets[i];
					bool		found = false;

					for (;;)
					{
						uint64		cur = slots64[pos];

						if (cur == target)
						{
							found = true;
							break;
						}
						if ((uint16) (cur >> 48) != gen)
						{
							slots64[pos] = target;
							fv->count++;
							break;
						}
						pos = (pos + 1) & mask;
					}
					if (!found)
					{
						uint64		kh = HnswDistFilterKeyHashFromTid48(sq.rel_hash, tid48);
						BlockNumber ub = (BlockNumber) (tid48 >> 16);
						OffsetNumber uo = (OffsetNumber) (tid48 & 0xFFFFU);

						ItemPointerSet(&unvisited[ulen].indextid, ub, uo);
						u_blknos[ulen] = ub;
						u_offnos[ulen] = uo;
						key_hashes[ulen] = kh;
						HnswMorphCachePrefetchDirFromHash(kh);
						ulen++;
					}
				}
			}
		}

		if (tuples != NULL)
			(*tuples) += ulen;
		if (ulen <= 0)
			continue;

		q_code_probes += (uint32) ulen;

		/* Step 3: Probe 2-choice 16-way HashDir -> split hits vs misses + 2-stage prefetch */
		{
			uint8		hit_idxs[256];
			uint8		miss_idxs[256];
			uint8		late_idxs[256];
			HnswMorphCacheBatchAccept acc_buf[256];
			int			n_hits = 0;
			int			n_miss = 0;
			int			n_late = 0;
			int			n_acc = 0;
			uint64		cur_tail = pg_atomic_read_u64(&ctrl->tail_off);
			BlockNumber miss_blks[256];
			uint16		miss_linps[256];
			CalicoOptimisticSlot tmp_slots[256];
			uint8		res_idxs[256];
			uint8		rem_idxs[256];
			BlockNumber rem_blks[256];
			uint16		rem_linps[256];
			BlockNumber missing_blks[264];
			int			n_res = 0;
			int			n_rem = 0;
			int			missing_cnt = 0;
			bool		async_started = false;
			instr_time	t_hop_io_start;

			INSTR_TIME_SET_ZERO(t_hop_io_start);

			for (int j = 0; j < ulen; j++)
			{
				if (HnswMorphCacheProbeDir(key_hashes[j], &dir_hits[j]) &&
					HnswMorphCacheMetaOff(dir_hits[j].meta) >= cur_tail)
				{
					hit_idxs[n_hits++] = (uint8) j;
					HnswMorphCachePrefetchRecord(dir_hits[j].meta, pref_code_bytes);
				}
				else
				{
					BlockNumber blkno = u_blknos[j];
					OffsetNumber offno = u_offnos[j];

					miss_idxs[n_miss] = (uint8) j;
					miss_blks[n_miss] = blkno;
					miss_linps[n_miss] = likely(offno >= FirstOffsetNumber &&
												offno <= (BLCKSZ - SizeOfPageHeaderData) / sizeof(ItemIdData))
						? (uint16) (offsetof(PageHeaderData, pd_linp) + (offno - 1) * sizeof(ItemIdData))
						: 0;
					miss_etups[j] = NULL;
					miss_limits[j] = 0;
					calico_optimistic_prefetch_block(read_handle, blkno);
					n_miss++;
				}
			}

			/* Start io_uring async reads for misses BEFORE scoring hits (full CPU/IO overlap) */
			if (n_miss > 0)
			{
				(void) calico_optimistic_lookup_batch_slots_noprefetch_linp(
					read_handle, miss_blks, n_miss, tmp_slots, miss_linps);

				for (int k = 0; k < n_miss; k++)
				{
					uint8		j = miss_idxs[k];

					miss_slots[j] = tmp_slots[k];
					if (tmp_slots[k].resident && tmp_slots[k].opt_valid)
						res_idxs[n_res++] = j;
					else
					{
						if (!tmp_slots[k].resident)
							missing_blks[missing_cnt++] = miss_blks[k];
						rem_idxs[n_rem] = j;
						rem_blks[n_rem] = miss_blks[k];
						rem_linps[n_rem] = miss_linps[k];
						n_rem++;
					}
				}

				if (missing_cnt > 0)
				{
					q_io_hops++;
					if (q_io_hops >= 2U)
						cur_max_b = 8;
					else if (cur_max_b < 4)
						cur_max_b = 4;

					/*
					 * Piggyback lookahead prefetch of next frontier neighborPages
					 * that lack cached Adj right onto this io_uring batch!
					 */
					if (cur_max_b > 1 && clen > 0 && missing_cnt < CALICO_ASYNC_BATCH_MAX)
					{
						BlockNumber look_blks[12];
						CalicoOptimisticSlot look_slots[12];
						int			n_look = Min(clen, 12);
						int			n_probe = 0;

						for (int hi = 0; hi < n_look; hi++)
						{
							const HnswMorphCacheCand *hc = &c_heap[hi];
							uint64		h_tid48;
							uint64		h_kh;
							HnswMorphCacheDirHit h_hit;

							if (wlen >= ef_trav && hc->dist_hat > w_heap[0].dist_hat)
								continue;
							if (!BlockNumberIsValid(hc->neighborPage))
								continue;
							h_tid48 = ((uint64) hc->blkno << 16) | (uint64) hc->offno;
							h_kh = HnswDistFilterKeyHashFromTid48(sq.rel_hash, h_tid48);
							if (HnswMorphCacheProbeDir(h_kh, &h_hit) &&
								HnswMorphCacheMetaOff(h_hit.meta) >= cur_tail &&
								HnswMorphCacheMetaHasAdj(h_hit.meta))
								continue;
							look_blks[n_probe++] = hc->neighborPage;
						}
						if (n_probe > 0)
						{
							int			added = 0;
							int			limit = Min(8,
													CALICO_ASYNC_BATCH_MAX - missing_cnt);

							(void) calico_optimistic_lookup_batch_slots_noprefetch(
								read_handle, look_blks, n_probe, look_slots);
							for (int k = 0; k < n_probe && added < limit; k++)
							{
								if (!look_slots[k].resident)
								{
									missing_blks[missing_cnt++] = look_blks[k];
									added++;
								}
							}
						}
					}

					{
						int			first_chunk = Min(missing_cnt, CALICO_ASYNC_BATCH_MAX);

						if (async_batch == NULL)
							async_batch = (CalicoAsyncBatch *) palloc(sizeof(CalicoAsyncBatch));
						INSTR_TIME_SET_CURRENT(t_hop_io_start);
						CalicoAsyncBatchStart(async_batch,
											  RelationGetSmgr(index),
											  index->rd_rel->relpersistence,
											  MAIN_FORKNUM,
											  missing_blks,
											  first_chunk);
						async_started = async_batch->active;
					}
				}
			}

			/* Score all MorphCache code hits in one zero-memcpy VNNI/AVX2 batch concurrently with io_uring */
			if (n_hits > 0)
			{
				bool		have_cutoff = (wlen >= ef_trav);
				float		cutoff = have_cutoff ? w_heap[0].dist_hat : FLT_MAX;

				HnswMorphCacheEvalHitBatch(&sq, u_blknos, u_offnos, dir_hits,
									 hit_idxs, n_hits, cutoff, have_cutoff, mark_hits,
									 acc_buf, &n_acc, late_idxs, &n_late,
									 &q_code_hits, &q_l2_evals, &q_subbit_evals);

				for (int k = 0; k < n_acc; k++)
				{
					int			j = (int) acc_buf[k].idx;
					const HnswMorphCacheEvalOut *ev = &acc_buf[k].ev;

					if (wlen < ef_trav || ev->dist_hat < w_heap[0].dist_hat)
					{
						HnswMorphCacheCand cand;

						cand.dist_hat = ev->dist_hat;
						cand.sigma = ev->sigma;
						cand.blkno = u_blknos[j];
						cand.offno = u_offnos[j];
						cand.neighborPage = ev->neighborPage;
						cand.neighborOffno = ev->neighborOffno;
						cand.level = ev->level;
						cand.version = ev->version;
						cand.tier = ev->tier;
						cand.is_exact = false;
						HnswMorphCacheCommitCand(&cand, ef_trav, &c_heap, &clen,
										   &ccap, &c_on_stack, w_heap, &wlen,
										   &w_min_est);
					}
				}

				for (int k = 0; k < n_late; k++)
				{
					uint8		j = late_idxs[k];

					miss_etups[j] = NULL;
					miss_limits[j] = 0;
				}
			}

			/* Evaluate resident misses concurrently with io_uring */
			if (n_res > 0)
				HnswMorphCacheEvalMissSubsetAvx2(q, ef_trav, m, lm, index, support,
										   unvisited, miss_slots, miss_etups, miss_limits,
										   queryVec, optVecSize, optPrefetchBytes, minValidBytes,
										   buf_blocks, read_handle, &sq, store_adj_all, filter_cold_leaves,
										   true, leaf_tier, hub_tier, -1, true,
										   res_idxs, n_res,
										   &c_heap, &clen, &ccap, &c_on_stack,
										   w_heap, &wlen, &w_min_est, &q_trav_misses);

			/* Complete io_uring batch (and any overflow chunk > 64) and evaluate fetched misses */
			if (async_started)
				CalicoAsyncBatchFinish(async_batch);
			if (missing_cnt > CALICO_ASYNC_BATCH_MAX)
				HnswMorphCacheReadBlocksChunked(index, missing_blks + CALICO_ASYNC_BATCH_MAX,
										  missing_cnt - CALICO_ASYNC_BATCH_MAX);
			if (missing_cnt > 0)
			{
				instr_time	t_hop_io_end;

				INSTR_TIME_SET_CURRENT(t_hop_io_end);
				INSTR_TIME_SUBTRACT(t_hop_io_end, t_hop_io_start);
				q_hop_ios += (uint32) missing_cnt;
				q_hop_io_us += (uint32) INSTR_TIME_GET_MICROSEC(t_hop_io_end);
			}

			if (n_rem > 0)
			{
				(void) calico_optimistic_lookup_batch_slots_noprefetch_linp(
					read_handle, rem_blks, n_rem, tmp_slots, rem_linps);
				for (int k = 0; k < n_rem; k++)
					miss_slots[rem_idxs[k]] = tmp_slots[k];

				HnswMorphCacheEvalMissSubsetAvx2(q, ef_trav, m, lm, index, support,
										   unvisited, miss_slots, miss_etups, miss_limits,
										   queryVec, optVecSize, optPrefetchBytes, minValidBytes,
										   buf_blocks, read_handle, &sq, store_adj_all, filter_cold_leaves,
										   true, leaf_tier, hub_tier, -1, true,
										   rem_idxs, n_rem,
										   &c_heap, &clen, &ccap, &c_on_stack,
										   w_heap, &wlen, &w_min_est, &q_trav_misses);
			}

			/* Handle rare raced/stale-gen/retired-epoch hits cleanly from disk */
			if (unlikely(n_late > 0))
			{
				BlockNumber l_blks[256];
				uint16		l_linps[256];
				BlockNumber l_miss[256];
				int			l_nm = 0;

				for (int k = 0; k < n_late; k++)
				{
					uint8		j = late_idxs[k];
					BlockNumber blkno = u_blknos[j];
					OffsetNumber offno = u_offnos[j];

					l_blks[k] = blkno;
					l_linps[k] = likely(offno >= FirstOffsetNumber &&
										offno <= (BLCKSZ - SizeOfPageHeaderData) / sizeof(ItemIdData))
						? (uint16) (offsetof(PageHeaderData, pd_linp) + (offno - 1) * sizeof(ItemIdData))
						: 0;
				}
				(void) calico_optimistic_lookup_batch_slots_noprefetch_linp(
					read_handle, l_blks, n_late, tmp_slots, l_linps);
				for (int k = 0; k < n_late; k++)
				{
					if (!tmp_slots[k].resident)
						l_miss[l_nm++] = l_blks[k];
				}
				if (l_nm > 0)
				{
					HnswMorphCacheReadBlocksChunked(index, l_miss, l_nm);
					(void) calico_optimistic_lookup_batch_slots_noprefetch_linp(
						read_handle, l_blks, n_late, tmp_slots, l_linps);
				}
				for (int k = 0; k < n_late; k++)
					miss_slots[late_idxs[k]] = tmp_slots[k];

				HnswMorphCacheEvalMissSubsetAvx2(q, ef_trav, m, lm, index, support,
										   unvisited, miss_slots, miss_etups, miss_limits,
										   queryVec, optVecSize, optPrefetchBytes, minValidBytes,
										   buf_blocks, read_handle, &sq, store_adj_all, filter_cold_leaves,
										   true, leaf_tier, hub_tier, -1, (sq.sp_curr_epoch < 3U),
										   late_idxs, n_late,
										   &c_heap, &clen, &ccap, &c_on_stack,
										   w_heap, &wlen, &w_min_est, &q_trav_misses);
			}
		}
	}

	/* Step 4: Single Unified Batched Final Rerank + Zero-Churn Tier Promotion */
	if (wlen > 0)
	{
		static const float sigma_const_tier[4] = {2.298f, 1.463f, 0.7555f, 0.3675f};
		const float sigma_mult = 2.0f;
		int			core_k = Min(wlen, Max(16, ef / 5));
		int			ver_idxs[128];
		int			max_ver = Min(wlen, (int) lengthof(ver_idxs));
		int			n_ver = 0;
		int			k_val = 10;
		int			eval_len = Min(wlen, ef);

		qsort(w_heap, (Size) wlen, sizeof(HnswMorphCacheWorkEntry), HnswMorphCacheCmpWorkAsc);

		/*
		 * Free counterfactual tier-sigma sample over w_heap[0..eval_len-1] for the
		 * stateless noise-vs-gap precision floor policy (zero extra distance evaluations).
		 * Guarded by (eval_len > core_k && eval_len >= 2 * k_val) so small beams
		 * never distort frontier_gap.
		 */
		if (eval_len > core_k && eval_len >= 2 * k_val)
		{
			float		kth_dist = w_heap[k_val - 1].dist_hat;
			float		gap = w_heap[eval_len - 1].dist_hat - kth_dist;
			float		sig_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
			uint32		sig_cnt = 0;

			if (gap > 0.0f && isfinite(gap))
			{
				cost_sample.frontier_gap = gap;
				for (int i = 0; i < eval_len; i++)
				{
					if (!w_heap[i].deleted && !w_heap[i].is_exact && w_heap[i].sigma > 0.0f)
					{
						float		inv_from = 1.0f / sigma_const_tier[w_heap[i].tier & 3U];

						for (int t = 0; t < 4; t++)
							sig_sum[t] += w_heap[i].sigma * (sigma_const_tier[t] * inv_from);
						sig_cnt++;
					}
				}
				if (sig_cnt > 0)
				{
					float		inv_cnt = 1.0f / (float) sig_cnt;

					for (int t = 0; t < 4; t++)
						cost_sample.cf_sigma[t] = sig_sum[t] * inv_cnt;
				}
				else
				{
					cost_sample.frontier_gap = 0.0f;
				}
			}
		}

		/* Combine top-core_k + calibrated 2-sigma tail contenders into ONE single io_uring batch */
		for (int i = 0; i < core_k && n_ver < max_ver; i++)
		{
			if (!w_heap[i].deleted && !w_heap[i].is_exact)
				ver_idxs[n_ver++] = i;
		}
		if (core_k < wlen)
		{
			/*
			 * Compute k-th smallest upper confidence bound (dist_hat + 2*sigma) across
			 * all candidates so mixed exact/noisy beams never under-rerank when a single
			 * exact miss happens to sit at rank k behind noisy downward outliers.
			 */
			float		top_ucb[10];
			int			n_ucb = 0;
			float		k_bound = FLT_MAX;

			for (int i = 0; i < wlen; i++)
			{
				float		ucb;

				if (w_heap[i].deleted)
					continue;
				ucb = w_heap[i].dist_hat + sigma_mult * w_heap[i].sigma;
				if (n_ucb < 10)
				{
					int			pos = n_ucb++;

					while (pos > 0 && top_ucb[pos - 1] > ucb)
					{
						top_ucb[pos] = top_ucb[pos - 1];
						pos--;
					}
					top_ucb[pos] = ucb;
				}
				else if (ucb < top_ucb[9])
				{
					int			pos = 9;

					while (pos > 0 && top_ucb[pos - 1] > ucb)
					{
						top_ucb[pos] = top_ucb[pos - 1];
						pos--;
					}
					top_ucb[pos] = ucb;
				}
			}
			if (n_ucb > 0)
				k_bound = top_ucb[n_ucb - 1];

			for (int i = core_k; i < wlen && n_ver < max_ver; i++)
			{
				if (!w_heap[i].deleted && !w_heap[i].is_exact &&
					(w_heap[i].dist_hat - sigma_mult * w_heap[i].sigma) <= k_bound)
					ver_idxs[n_ver++] = i;
			}
		}
		if (n_ver > 0)
		{
			HnswMorphCacheVerifyWorkBatchAvx2(q, index, support,
										queryVec, optVecSize,
										optPrefetchBytes, minValidBytes,
										buf_blocks, read_handle, &sq,
										m, lm, rerank_promo_tier, rerank_promo_gated,
										w_heap, ver_idxs, n_ver,
										&q_rerank_ios, &q_rerank_io_us);
			q_rerank_verified += (uint32) n_ver;
		}

		/* Assemble final sorted HnswFastResultCand[] (verified non-deleted first, then tail) */
		qsort(w_heap, (Size) wlen, sizeof(HnswMorphCacheWorkEntry), HnswMorphCacheCmpWorkAsc);

		{
			int			out_n = 0;
			double		max_ver_dist = -DBL_MAX;

			for (int i = 0; i < wlen && out_n < ef; i++)
			{
				if (!w_heap[i].deleted && w_heap[i].is_exact)
				{
					w_heap_out[out_n].distance = (double) w_heap[i].dist_hat;
					w_heap_out[out_n].blkno = w_heap[i].blkno;
					w_heap_out[out_n].offno = w_heap[i].offno;
					w_heap_out[out_n]._pad = 0;
					if (w_heap_out[out_n].distance > max_ver_dist)
						max_ver_dist = w_heap_out[out_n].distance;
					out_n++;
				}
			}
			for (int i = 0; i < wlen && out_n < ef; i++)
			{
				if (!w_heap[i].deleted && !w_heap[i].is_exact)
				{
					double		d = (double) w_heap[i].dist_hat;

					if (max_ver_dist > -DBL_MAX && d < max_ver_dist)
						d = max_ver_dist;
					w_heap_out[out_n].distance = d;
					w_heap_out[out_n].blkno = w_heap[i].blkno;
					w_heap_out[out_n].offno = w_heap[i].offno;
					w_heap_out[out_n]._pad = 0;
					out_n++;
				}
			}
			*wlen_out = out_n;
		}
	}
	else
	{
		*wlen_out = 0;
	}

	/* Update per-backend telemetry & global N-oblivious per-byte utility controller */
	hnsw_morphcache_stats.queries++;
	hnsw_morphcache_stats.code_probes += q_code_probes;
	hnsw_morphcache_stats.code_hits += q_code_hits;
	hnsw_morphcache_stats.adj_probes += q_adj_probes;
	hnsw_morphcache_stats.adj_hits += q_adj_hits;
	hnsw_morphcache_stats.trav_misses += q_trav_misses;
	hnsw_morphcache_stats.l2_evals += q_l2_evals;
	hnsw_morphcache_stats.subbit_evals += q_subbit_evals;
	hnsw_morphcache_stats.pivot_verified += q_pivot_verified;
	hnsw_morphcache_stats.rerank_verified += q_rerank_verified;

	cost_sample.code_probes = q_code_probes;
	(void) q_hops;
	(void) q_hop_ios;
	(void) q_hop_io_us;
	(void) q_rerank_ios;
	(void) q_rerank_io_us;
	HnswMorphCacheRecordQueryOutcome((int) sq.dim,
							   q_code_probes, q_code_hits,
							   q_adj_probes, q_adj_hits,
							   &cost_sample);

	if (unlikely(async_batch != NULL))
		pfree(async_batch);
	if (!c_on_stack)
		pfree(c_heap);
	if (!w_on_stack)
		pfree(w_heap);
	return true;
}

static pg_noinline bool
HnswSearchLayerMorphCache(char *base, HnswQuery *q, List *ep,
						  const HnswFastCand *single_ep,
						  int ef, Relation index, HnswSupport *support, int m,
						  visited_hash *v, bool initVisited, int64 *tuples,
						  const Vector *queryVec, Size optVecSize,
						  Size optPrefetchBytes, Size minValidBytes,
						  const char *buf_blocks, CalicoReadHandle *read_handle,
						  HnswFastResultCand *w_heap_out, int *wlen_out)
{
	volatile bool ok = false;

	if (!HnswDistFilterAcquireLayout(true, queryVec->dim))
		return false;

	PG_TRY();
	{
		ok = HnswSearchLayerMorphCacheBody(base, q, ep, single_ep,
										   ef, index, support, m,
										   v, initVisited, tuples,
										   queryVec, optVecSize,
										   optPrefetchBytes, minValidBytes,
										   buf_blocks, read_handle,
										   w_heap_out, wlen_out);
	}
	PG_FINALLY();
	{
		HnswDistFilterReleaseLayout();
	}
	PG_END_TRY();

	return ok;
}
#endif

static pg_noinline List *
HnswSearchLayerDiskFastCore(char *base, HnswQuery * q, List *ep,
							const HnswFastCand *single_ep,
							int ef, int lc,
							Relation index, HnswSupport * support, int m,
							visited_hash * v, bool initVisited, int64 *tuples,
							bool have_opt_distance, bool canOptDistance,
							const Vector *queryVec, Size optVecSize,
							Size optPrefetchBytes,
							HnswFastResultCand *inline_buf, int inline_cap,
							HnswFastResultCand **fast_out, int *fast_count_out)
{
	List	   *w = NIL;
	HnswFastCand c_stack[256];
	HnswFastResultCand w_stack[64];
	HnswFastCand *c_heap = c_stack;
	HnswFastResultCand *w_heap;
	int			clen = 0;
	int			ccap = lengthof(c_stack);
	bool		c_on_stack = true;
	int			wlen = 0;
	bool		w_on_stack;
	visited_hash vh;
	bool		use_local_v = (v == NULL);
	int			lm = HnswGetLayerM(m, lc);
	HnswUnvisited stack_unvisited[64];
	CalicoOptimisticSlot stack_slots[64];
	HnswElementTuple stack_etups[64];
	uint16		stack_limits[64];
	uint64		stack_key_hashes[64];
	HnswUnvisited *unvisited;
	CalicoOptimisticSlot *unvisited_slots;
	HnswElementTuple *cand_etups;
	uint16	   *cand_limits;
	uint64	   *key_hashes;
	int			unvisitedLength;
	uint64		stack_visited_buf[128];
	CalicoAsyncBatch *async_batch = NULL;
	const bool	doPrefetch = hnsw_enable_prefetch;
	const bool	optActive = (calico_enable_optimistic_reads &&
							 support != NULL &&
							 calico_is_active() &&
							 !RelationUsesLocalBuffers(index));
	CalicoReadHandle *const read_handle = optActive ? &support->read_handle : NULL;
	const char *const buf_blocks = BufferBlocks;
	HnswDistFilterQuery sq;
	Size		rawPrefetchBytes;
	Size		minValidBytes;
	bool		doStepPrefetch;
	const bool	doPipe = (doPrefetch && optActive && lc == 0);

	if (likely(ef <= lengthof(w_stack)))
	{
		w_heap = w_stack;
		w_on_stack = true;
	}
	else
	{
		w_heap = palloc_array_checked(HnswFastResultCand, ef);
		w_on_stack = false;
	}

	if (likely(lm <= lengthof(stack_unvisited)))
	{
		unvisited = stack_unvisited;
		unvisited_slots = stack_slots;
		cand_etups = stack_etups;
		cand_limits = stack_limits;
		key_hashes = stack_key_hashes;
	}
	else
	{
		unvisited = palloc_array_checked(HnswUnvisited, lm);
		unvisited_slots = palloc_array_checked(CalicoOptimisticSlot, lm);
		cand_etups = palloc_array_checked(HnswElementTuple, lm);
		cand_limits = palloc_array_checked(uint16, lm);
		key_hashes = palloc_array_checked(uint64, lm);
	}

	if (!have_opt_distance)
		HnswInitOptDistanceParams(q, index, support, &canOptDistance,
								  &queryVec, &optVecSize, &optPrefetchBytes);

	rawPrefetchBytes = doPrefetch ? optPrefetchBytes : 0;
	minValidBytes = offsetof(HnswElementTupleData, data) + optVecSize;
	doStepPrefetch = (doPrefetch && canOptDistance && optPrefetchBytes > 0);
	sq.active = false;

	if (use_local_v)
	{
		memset(&vh, 0, sizeof(vh));
		v = &vh;
		initVisited = true;
	}

	if (initVisited)
		hnsw_fast_visited_init(&v->tids, ef, m,
							  use_local_v ? stack_visited_buf : NULL,
							  use_local_v ? lengthof(stack_visited_buf) : 0);

#ifdef HNSW_DIST_FILTER_CAN_AVX2
	if (lc == 0 && hnsw_enable_morphcache && optActive && doStepPrefetch &&
		canOptDistance && queryVec != NULL && hnsw_dist_filter_cpu_ok &&
		queryVec->dim >= HNSW_DIST_FILTER_MIN_DIM &&
		queryVec->dim <= HNSW_DIST_FILTER_MAX_DIM)
	{
		if (HnswSearchLayerMorphCache(base, q, ep, single_ep, ef, index, support, m,
									  v, initVisited, tuples, queryVec, optVecSize,
									  optPrefetchBytes, minValidBytes, buf_blocks,
									  read_handle, w_heap, &wlen))
		{
			if (use_local_v)
				hnsw_fast_visited_free(&vh.tids);
			goto emit_results;
		}
	}
#endif

	{
		bool		df_layout_held = false;

		if (lc == 0 && !hnsw_enable_morphcache && hnsw_enable_dist_filter &&
			optActive && doStepPrefetch &&
			queryVec != NULL && queryVec->dim >= HNSW_DIST_FILTER_MIN_DIM)
		{
			df_layout_held = HnswDistFilterAcquireLayout(false, queryVec->dim);
			if (df_layout_held)
			{
				HnswDistFilterPrepareQuery(&sq,
										   index->rd_locator.dbOid,
										   index->rd_locator.relNumber,
										   (support->vectorDistance == HNSW_VECTOR_DISTANCE_L2),
										   support->isHalfvec,
										   queryVec);
				if (sq.active)
					hnsw_dist_filter_stats.queries++;
				else
				{
					HnswDistFilterReleaseLayout();
					df_layout_held = false;
				}
			}
		}

		if (likely(single_ep != NULL))
		{
			if (initVisited)
			{
				(void) hnsw_fast_visited_insert(&v->tids,
												single_ep->blkno,
												single_ep->offno);
				if (tuples != NULL)
					(*tuples)++;
			}

			c_heap[0] = *single_ep;
			clen = 1;
			w_heap[0].distance = single_ep->distance;
			w_heap[0].blkno = single_ep->blkno;
			w_heap[0].offno = single_ep->offno;
			w_heap[0]._pad = 0;
			wlen = 1;
		}
		else
		{
			ListCell   *lc2;

			foreach(lc2, ep)
			{
				HnswSearchCandidate *sc = (HnswSearchCandidate *) lfirst(lc2);
				HnswElement ep_el = HnswPtrAccess(base, sc->element);
				HnswFastCand cand;

				if (initVisited)
				{
					(void) hnsw_fast_visited_insert(&v->tids, ep_el->blkno, ep_el->offno);
					if (tuples != NULL)
						(*tuples)++;
				}

				cand.distance = sc->distance;
				cand.blkno = ep_el->blkno;
				cand.neighborPage = ep_el->neighborPage;
				cand.offno = ep_el->offno;
				cand.neighborOffno = ep_el->neighborOffno;
				cand.level = ep_el->level;
				cand.version = ep_el->version;

				if (unlikely(clen == ccap))
				{
					int			newcap = ccap * 2;

					if (c_on_stack)
					{
						HnswFastCand *nc = palloc_array_checked(HnswFastCand, newcap);

						memcpy(nc, c_heap, sizeof(HnswFastCand) * (Size) clen);
						c_heap = nc;
						c_on_stack = false;
					}
					else
						c_heap = (HnswFastCand *) repalloc(c_heap,
														   sizeof(HnswFastCand) * (Size) newcap);
					ccap = newcap;
				}
				c_heap[clen] = cand;
				HnswFastHeapSiftUpMin(c_heap, clen++);

				if (wlen < ef)
				{
					int			pos = wlen++;

					w_heap[pos].distance = cand.distance;
					w_heap[pos].blkno = cand.blkno;
					w_heap[pos].offno = cand.offno;
					w_heap[pos]._pad = 0;
					HnswFastHeapSiftUpMax(w_heap, pos);
				}
				else if (cand.distance < w_heap[0].distance)
				{
					w_heap[0].distance = cand.distance;
					w_heap[0].blkno = cand.blkno;
					w_heap[0].offno = cand.offno;
					w_heap[0]._pad = 0;
					HnswFastHeapSiftDownMax(w_heap, wlen, 0);
				}
			}
		}

		while (clen > 0)
		{
			HnswFastCand c = c_heap[0];
			BlockNumber p0_page = InvalidBlockNumber;
			OffsetNumber p0_off = InvalidOffsetNumber;
			uint8		p0_level = 0;
			int			p0_stage = 0;
			int			p0_at_i = -2;
			uint32		p0_buf_id = 0;

			if (wlen > 0 && c.distance > w_heap[0].distance)
				break;

#ifdef HNSW_DIST_FILTER_CAN_AVX2
			if (HNSW_BEAM_BATCH_SIZE > 1 && sq.active && doStepPrefetch &&
				canOptDistance && queryVec != NULL && hnsw_dist_filter_cpu_ok)
			{
				HnswStepBeamBatchDistFiltered(q, ef, lc, m, lm, index, support, v,
											  tuples, queryVec, optVecSize,
											  optPrefetchBytes, minValidBytes,
											  buf_blocks, read_handle, doPipe,
											  &sq, &async_batch,
											  &c_heap, &clen, &ccap, &c_on_stack,
											  w_heap, &wlen);
				continue;
			}
#endif

			c_heap[0] = c_heap[--clen];
			if (clen > 0)
				HnswFastHeapSiftDownMin(c_heap, clen, 0);

			if (doPipe && clen > 0 &&
				(wlen == 0 || c_heap[0].distance <= w_heap[0].distance))
			{
				p0_page = c_heap[0].neighborPage;
				p0_off = c_heap[0].neighborOffno;
				p0_level = c_heap[0].level;
				calico_optimistic_prefetch_block(read_handle, p0_page);
				p0_stage = 1;
			}

#ifdef HNSW_DIST_FILTER_CAN_AVX2
			if (sq.active && doStepPrefetch && canOptDistance &&
				queryVec != NULL && hnsw_dist_filter_cpu_ok)
				HnswLoadUnvisitedDistFiltered(c.neighborPage, c.neighborOffno, c.level, c.version,
										  unvisited, &unvisitedLength, v, index, support,
										  m, lm, lc, unvisited_slots,
										  rawPrefetchBytes, minValidBytes,
										  canOptDistance ? cand_etups : NULL,
										  canOptDistance ? cand_limits : NULL,
										  &async_batch,
										  sq.rel_hash, true, key_hashes);
			else
#endif
				HnswLoadUnvisitedRaw(c.neighborPage, c.neighborOffno, c.level, c.version,
									 unvisited, &unvisitedLength, v, index, support,
									 m, lm, lc, unvisited_slots,
									 rawPrefetchBytes, minValidBytes,
									 canOptDistance ? cand_etups : NULL,
									 canOptDistance ? cand_limits : NULL,
									 &async_batch);

			if (tuples != NULL)
				(*tuples) += unvisitedLength;

			if (likely(async_batch == NULL || !async_batch->active))
			{
#ifdef HNSW_DIST_FILTER_CAN_AVX2
				if (sq.active && doStepPrefetch && canOptDistance &&
					queryVec != NULL && unvisitedLength > 0 && hnsw_dist_filter_cpu_ok)
				{
					if (hnsw_dist_filter_cpu_vnni)
						HnswScoreDiskFastResidentDistFilteredVnni(q, ef, lc, m, lm, index, support,
															  unvisited, unvisitedLength, unvisited_slots,
															  cand_etups, cand_limits,
															  queryVec, optVecSize,
															  optPrefetchBytes, minValidBytes,
															  buf_blocks, read_handle, doPipe,
															  &sq, &async_batch, key_hashes,
															  p0_page, p0_off, p0_level,
															  p0_stage, p0_at_i, p0_buf_id,
															  &c_heap, &clen, &ccap, &c_on_stack,
															  w_heap, &wlen);
					else
						HnswScoreDiskFastResidentDistFilteredAvx2(q, ef, lc, m, lm, index, support,
															  unvisited, unvisitedLength, unvisited_slots,
															  cand_etups, cand_limits,
															  queryVec, optVecSize,
															  optPrefetchBytes, minValidBytes,
															  buf_blocks, read_handle, doPipe,
															  &sq, &async_batch, key_hashes,
															  p0_page, p0_off, p0_level,
															  p0_stage, p0_at_i, p0_buf_id,
															  &c_heap, &clen, &ccap, &c_on_stack,
															  w_heap, &wlen);
				}
				else
#endif
#if !defined(VECTOR_NATIVE_AVX_FMA) && defined(USE_DISPATCH)
				if (likely(canOptDistance && queryVec != NULL && vector_has_avx_fma))
				{
					HnswScoreDiskFastResidentAvxFma(q, ef, lc, m, lm, index, support,
													unvisited, unvisitedLength, unvisited_slots,
													cand_etups, cand_limits,
													queryVec, optVecSize,
													optPrefetchBytes, minValidBytes,
													buf_blocks, read_handle, doStepPrefetch, doPipe,
													p0_page, p0_off, p0_level,
													p0_stage, p0_at_i, p0_buf_id,
													&c_heap, &clen, &ccap, &c_on_stack,
													w_heap, &wlen);
				}
				else
#endif
				{
					HnswScoreDiskFastResidentBody(q, ef, lc, m, lm, index, support,
												  unvisited, unvisitedLength, unvisited_slots,
												  cand_etups, cand_limits,
												  canOptDistance, queryVec, optVecSize,
												  optPrefetchBytes, minValidBytes,
												  buf_blocks, read_handle, doStepPrefetch, doPipe,
												  p0_page, p0_off, p0_level,
												  p0_stage, p0_at_i, p0_buf_id,
												  &c_heap, &clen, &ccap, &c_on_stack,
												  w_heap, &wlen, false);
				}
			}
			else
			{
				HnswEvalAsyncUnvisitedBatchFast(q, ef, lc, index, support,
												canOptDistance, queryVec, optVecSize,
												optPrefetchBytes,
												unvisited, unvisitedLength,
												unvisited_slots, async_batch,
												&c_heap, &clen, &ccap, &c_on_stack,
												w_heap, &wlen);
			}
		}

		if (df_layout_held)
			HnswDistFilterReleaseLayout();
	}

	if (use_local_v)
		hnsw_fast_visited_free(&vh.tids);

	if (unlikely(async_batch != NULL))
		pfree(async_batch);

	for (int rem = wlen - 1; rem > 0; rem--)
	{
		HnswFastResultCand top = w_heap[0];

		w_heap[0] = w_heap[rem];
		w_heap[rem] = top;
		HnswFastHeapSiftDownMax(w_heap, rem, 0);
	}

emit_results:
	if (!c_on_stack)
		pfree(c_heap);
	if (unlikely(lm > lengthof(stack_unvisited)))
	{
		pfree(unvisited);
		pfree(unvisited_slots);
		pfree(cand_etups);
		pfree(cand_limits);
		pfree(key_hashes);
	}

	if (fast_out != NULL)
	{
		*fast_count_out = wlen;
		if (wlen == 0)
		{
			*fast_out = NULL;
			if (!w_on_stack)
				pfree(w_heap);
		}
		else if (w_on_stack)
		{
			HnswFastResultCand *out;

			if (inline_buf != NULL && wlen <= inline_cap)
				out = inline_buf;
			else
				out = palloc_array_checked(HnswFastResultCand, wlen);

			memcpy(out, w_heap, sizeof(HnswFastResultCand) * (Size) wlen);
			*fast_out = out;
		}
		else
		{
			*fast_out = w_heap;
		}
		return NIL;
	}

	w = HnswMaterializeFastList(base, q, index, support, w_heap, wlen);
	if (!w_on_stack)
		pfree(w_heap);

	return w;
}

List *
HnswSearchLayerDiskFast(char *base, HnswQuery * q, List *ep, int ef, int lc,
						Relation index, HnswSupport * support, int m,
						visited_hash * v, bool initVisited, int64 *tuples,
						HnswFastResultCand *inline_buf, int inline_cap,
						HnswFastResultCand **fast_out, int *fast_count_out)
{
	return HnswSearchLayerDiskFastCore(base, q, ep, NULL, ef, lc, index, support, m,
									   v, initVisited, tuples,
									   false, false, NULL, 0, 0,
									   inline_buf, inline_cap, fast_out, fast_count_out);
}

bool
HnswSearchLayerFastCands(char *base, HnswQuery * q, List *ep, int ef, int lc,
						 Relation index, HnswSupport * support, int m,
						 visited_hash * v, int64 *tuples,
						 HnswFastResultCand *inline_buf, int inline_cap,
						 HnswFastResultCand **fast_out, int *fast_count_out)
{
	if (unlikely(index == NULL || ef <= 0))
		return false;

	HnswSearchLayerDiskFast(base, q, ep, ef, lc, index, support, m, v, true, tuples,
							inline_buf, inline_cap, fast_out, fast_count_out);
	return true;
}

static pg_attribute_always_inline void
HnswScoreUpperResidentBody(HnswQuery *q, int lc, Relation index, HnswSupport *support,
						   const HnswUnvisited *unvisited, int unvisitedLength,
						   const CalicoOptimisticSlot *unvisited_slots,
						   HnswElementTuple *cand_etups, uint16 *cand_limits,
						   bool canOptDistance, const Vector *queryVec,
						   Size optVecSize, Size optPrefetchBytes, Size minValidBytes,
						   const char *buf_blocks, bool doStepPrefetch,
						   HnswFastCand *best_ptr, bool *improved_ptr,
						   bool force_avx_fma)
{
	int			i = 0;

#if defined(VECTOR_NATIVE_AVX_FMA) || defined(USE_DISPATCH)
	if (
#if !defined(VECTOR_NATIVE_AVX_FMA)
		force_avx_fma &&
#endif
		doStepPrefetch && canOptDistance && queryVec != NULL &&
		(optPrefetchBytes > 2048 || queryVec->dim >= HNSW_DIST_FILTER_MIN_DIM) &&
		unvisitedLength >= 4)
	{
		const Vector *cur_vecs[4];
		bool		have_cur = HnswResolveBatchVecs(unvisited, unvisited_slots,
													cand_etups, cand_limits, buf_blocks,
													optPrefetchBytes, minValidBytes,
													0, 4, cur_vecs) &&
			HnswValidateVecHeaders(cand_etups, queryVec, optVecSize, 0, 4);

		while (have_cur && i + 3 < unvisitedLength)
		{
			const Vector *next_vecs[4];
			int			rem_next = unvisitedLength - (i + 4);
			int			next_cnt = Min(4, rem_next);
			bool		have_next = false;
			float		dists[4];

			for (int pk = i + 8; pk < i + 12 && pk < unvisitedLength; pk++)
				HnswPrefetchLinpSlot(buf_blocks, &unvisited_slots[pk],
									 ItemPointerGetOffsetNumber(&unvisited[pk].indextid));

			if (next_cnt > 0)
			{
				have_next = HnswResolveBatchVecs(unvisited, unvisited_slots,
												 cand_etups, cand_limits, buf_blocks,
												 optPrefetchBytes, minValidBytes,
												 i + 4, next_cnt, next_vecs);
				if (have_next)
				{
					for (int k = next_cnt; k < 4; k++)
						next_vecs[k] = next_vecs[0];
				}
			}

			HnswComputeX4DistancesAvxFma(support, queryVec->dim, queryVec->x,
										 cur_vecs, next_vecs, have_next, dists);

			for (int k = 0; k < 4; k++)
			{
				int			idx = i + k;
				HnswElementTuple etup = cand_etups[idx];
				double		dist = (double) dists[k];
				bool		should_add = (dist < best_ptr->distance);
				uint8		level = 0;
				uint8		version = 0;
				ItemPointerData nb;

				ItemPointerSetInvalid(&nb);
				if (should_add)
				{
					level = etup->level;
					version = etup->version;
					nb = etup->neighbortid;
				}

				if (unlikely(!calico_optimistic_validate(unvisited_slots[idx].entry_ptr,
														 unvisited_slots[idx].version)))
				{
					const ItemPointerData *indextid = &unvisited[idx].indextid;
					HnswFastCand cand;

					if (HnswLoadFastCandSlow(ItemPointerGetBlockNumber(indextid),
											 ItemPointerGetOffsetNumber(indextid),
											 q, index, support,
											 canOptDistance, queryVec, optVecSize,
											 best_ptr->distance, false, &cand) &&
						likely(cand.level >= lc))
					{
						*best_ptr = cand;
						*improved_ptr = true;
					}
				}
				else if (should_add && likely(ItemPointerIsValid(&nb)) &&
						 likely(level >= lc))
				{
					best_ptr->distance = dist;
					best_ptr->blkno = ItemPointerGetBlockNumber(&unvisited[idx].indextid);
					best_ptr->offno = ItemPointerGetOffsetNumber(&unvisited[idx].indextid);
					best_ptr->level = level;
					best_ptr->version = version;
					best_ptr->neighborPage = ItemPointerGetBlockNumber(&nb);
					best_ptr->neighborOffno = ItemPointerGetOffsetNumber(&nb);
					*improved_ptr = true;
				}
			}

			i += 4;
			if (have_next && next_cnt == 4)
			{
				cur_vecs[0] = next_vecs[0];
				cur_vecs[1] = next_vecs[1];
				cur_vecs[2] = next_vecs[2];
				cur_vecs[3] = next_vecs[3];
				have_cur = HnswValidateVecHeaders(cand_etups, queryVec, optVecSize, i, 4);
			}
			else
				have_cur = false;
		}
	}
#endif

	for (; i < unvisitedLength; i++)
	{
		const ItemPointerData *indextid = &unvisited[i].indextid;
		BlockNumber blkno = ItemPointerGetBlockNumber(indextid);
		OffsetNumber offno = ItemPointerGetOffsetNumber(indextid);
		HnswFastCand cand;
		bool		accepted = false;

		if (doStepPrefetch && optPrefetchBytes <= 2048 &&
			(queryVec == NULL || queryVec->dim < HNSW_DIST_FILTER_MIN_DIM))
			HnswSteppedPrefetchAdvance(i, unvisitedLength, unvisited,
									   unvisited_slots, cand_etups,
									   cand_limits, optPrefetchBytes,
									   minValidBytes, buf_blocks);

		if (canOptDistance &&
			HnswLoadElementOptimisticSlotFastImpl(support, blkno, offno, &unvisited_slots[i],
												  cand_etups[i], buf_blocks,
												  queryVec, optVecSize,
												  best_ptr->distance, false,
												  force_avx_fma,
												  &cand, &accepted))
		{
			if (accepted && likely(cand.level >= lc))
			{
				*best_ptr = cand;
				*improved_ptr = true;
			}
		}
		else if (HnswLoadFastCandSlow(blkno, offno, q, index, support,
									  canOptDistance, queryVec, optVecSize,
									  best_ptr->distance, false, &cand))
		{
			if (likely(cand.level >= lc))
			{
				*best_ptr = cand;
				*improved_ptr = true;
			}
		}
	}
}

#if !defined(VECTOR_NATIVE_AVX_FMA) && defined(USE_DISPATCH)
static pg_noinline VECTOR_TARGET_AVX_FMA void
HnswScoreUpperResidentAvxFma(HnswQuery *q, int lc, Relation index, HnswSupport *support,
							 const HnswUnvisited *unvisited, int unvisitedLength,
							 const CalicoOptimisticSlot *unvisited_slots,
							 HnswElementTuple *cand_etups, uint16 *cand_limits,
							 const Vector *queryVec, Size optVecSize,
							 Size optPrefetchBytes, Size minValidBytes,
							 const char *buf_blocks, bool doStepPrefetch,
							 HnswFastCand *best_ptr, bool *improved_ptr)
{
	HnswScoreUpperResidentBody(q, lc, index, support, unvisited, unvisitedLength,
							   unvisited_slots, cand_etups, cand_limits, true,
							   queryVec, optVecSize, optPrefetchBytes, minValidBytes,
							   buf_blocks, doStepPrefetch, best_ptr, improved_ptr, true);
}
#endif

pg_noinline void
HnswSearchLayerUpperDiskFast(HnswQuery * q, HnswElement entryPoint,
							 Relation index, HnswSupport * support, int m,
							 bool canOptDistance, const Vector *queryVec,
							 Size optVecSize, Size optPrefetchBytes,
							 HnswFastCand *best_out)
{
	static uint64 hnsw_upper_visited_slots[256];
	static uint16 hnsw_upper_visited_gen = 0;
	HnswFastCand best;
	bool		ep_loaded = false;
	Size		minValidBytes = offsetof(HnswElementTupleData, data) + optVecSize;

	if (likely(canOptDistance))
	{
		uint64		opt_ver = 0;
		uint32		buf_id = 0;
		void	   *entry_ptr = NULL;

		if (likely(calico_optimistic_lookup_handle_frame(&support->read_handle,
														 entryPoint->blkno,
														 &opt_ver, &buf_id, &entry_ptr)))
		{
			CalicoOptimisticSlot ep_slot;
			HnswElementTuple etup;
			bool		ep_acc = false;

			ep_slot.entry_ptr = entry_ptr;
			ep_slot.version = opt_ver;
			ep_slot.frame_id = buf_id;
			ep_slot.resident = true;
			ep_slot.opt_valid = true;
			etup = HnswPrefetchSlotTupleEx(&ep_slot, entryPoint->offno,
										   optPrefetchBytes, minValidBytes);
			if (likely(HnswLoadElementOptimisticSlotFast(support, entryPoint->blkno,
														 entryPoint->offno,
														 &ep_slot, etup,
														 queryVec, optVecSize,
														 0.0, true,
														 &best, &ep_acc) && ep_acc))
				ep_loaded = true;
		}
	}

	if (unlikely(!ep_loaded))
	{
		if (unlikely(!HnswLoadFastCandSlow(entryPoint->blkno, entryPoint->offno,
										   q, index, support,
										   canOptDistance, queryVec, optVecSize,
										   0.0, true, &best)))
			elog(ERROR, "failed to load entry point element");
	}

	if (likely(entryPoint->level >= 1))
	{
		visited_hash upper_vh;
		uint64		upper_visited_buf[128];
		HnswUnvisited stack_unvisited[64];
		CalicoOptimisticSlot stack_slots[64];
		HnswElementTuple stack_etups[64];
		uint16		stack_limits[64];
		HnswUnvisited *unvisited;
		CalicoOptimisticSlot *unvisited_slots;
		HnswElementTuple *cand_etups;
		uint16	   *cand_limits;
		int			lm_max = HnswGetLayerM(m, 1);
		CalicoAsyncBatch *async_batch = NULL;
		const char *const buf_blocks = BufferBlocks;
		const bool	doPrefetch = hnsw_enable_prefetch;
		const Size	rawPrefetchBytes = doPrefetch ? optPrefetchBytes : 0;
		const bool	doStepPrefetch = (doPrefetch && canOptDistance && optPrefetchBytes > 0);
		const bool	use_static_visited = (canOptDistance && m <= 48);

		if (likely(lm_max <= lengthof(stack_unvisited)))
		{
			unvisited = stack_unvisited;
			unvisited_slots = stack_slots;
			cand_etups = stack_etups;
			cand_limits = stack_limits;
		}
		else
		{
			unvisited = palloc_array_checked(HnswUnvisited, lm_max);
			unvisited_slots = palloc_array_checked(CalicoOptimisticSlot, lm_max);
			cand_etups = palloc_array_checked(HnswElementTuple, lm_max);
			cand_limits = palloc_array_checked(uint16, lm_max);
		}

		upper_vh.tids.slots = NULL;
		upper_vh.tids.slots32 = NULL;
		upper_vh.tids.mask = 0;
		upper_vh.tids.count = 0;
		upper_vh.tids.grow_at = 0;
		upper_vh.tids.gen = 0;
		upper_vh.tids.on_stack = true;
		upper_vh.tids.alloc_ctx = CurrentMemoryContext;

		if (likely(use_static_visited))
		{
			upper_vh.tids.slots = hnsw_upper_visited_slots;
			upper_vh.tids.mask = lengthof(hnsw_upper_visited_slots) - 1;
			upper_vh.tids.grow_at = (lengthof(hnsw_upper_visited_slots) * 3) / 4;
		}

		for (int lc = entryPoint->level; lc >= 1; lc--)
		{
			int			lm = HnswGetLayerM(m, lc);
			bool		improved;

			if (likely(upper_vh.tids.slots == hnsw_upper_visited_slots))
			{
				hnsw_upper_visited_gen++;
				if (unlikely(hnsw_upper_visited_gen == 0))
				{
					memset(hnsw_upper_visited_slots, 0, sizeof(hnsw_upper_visited_slots));
					hnsw_upper_visited_gen = 1;
				}
				upper_vh.tids.gen = hnsw_upper_visited_gen;
				upper_vh.tids.count = 0;
			}
			else
			{
				hnsw_fast_visited_init(&upper_vh.tids, 1, m,
									   upper_visited_buf, lengthof(upper_visited_buf));
			}
			(void) hnsw_fast_visited_insert(&upper_vh.tids, best.blkno, best.offno);

			do
			{
				HnswFastCand c = best;
				int			unvisitedLength;

				improved = false;
				HnswLoadUnvisitedRaw(c.neighborPage, c.neighborOffno, c.level, c.version,
									 unvisited, &unvisitedLength, &upper_vh, index, support,
									 m, lm, lc, unvisited_slots,
									 rawPrefetchBytes,
									 minValidBytes,
									 canOptDistance ? cand_etups : NULL,
									 canOptDistance ? cand_limits : NULL,
									 &async_batch);

				if (likely(async_batch == NULL || !async_batch->active))
				{
#if !defined(VECTOR_NATIVE_AVX_FMA) && defined(USE_DISPATCH)
					if (likely(canOptDistance && queryVec != NULL && vector_has_avx_fma))
					{
						HnswScoreUpperResidentAvxFma(q, lc, index, support,
													 unvisited, unvisitedLength,
													 unvisited_slots, cand_etups, cand_limits,
													 queryVec, optVecSize, optPrefetchBytes,
													 minValidBytes, buf_blocks, doStepPrefetch,
													 &best, &improved);
					}
					else
#endif
					{
						HnswScoreUpperResidentBody(q, lc, index, support,
												   unvisited, unvisitedLength,
												   unvisited_slots, cand_etups, cand_limits,
												   canOptDistance, queryVec, optVecSize,
												   optPrefetchBytes, minValidBytes, buf_blocks,
												   doStepPrefetch, &best, &improved, false);
					}
				}
				else
				{
					HnswFastResultCand w_one;
					HnswFastCand tmp_c_stack[16];
					HnswFastCand *tmp_c_heap = tmp_c_stack;
					int			tmp_clen = 0;
					int			tmp_ccap = lengthof(tmp_c_stack);
					bool		tmp_c_on_stack = true;
					int			wlen = 1;

					w_one.distance = best.distance;
					w_one.blkno = best.blkno;
					w_one.offno = best.offno;
					w_one._pad = 0;

					HnswEvalAsyncUnvisitedBatchFast(q, 1, lc, index, support,
													canOptDistance, queryVec, optVecSize,
													optPrefetchBytes,
													unvisited, unvisitedLength,
													unvisited_slots, async_batch,
													&tmp_c_heap, &tmp_clen, &tmp_ccap, &tmp_c_on_stack,
													&w_one, &wlen);

					if (w_one.blkno != best.blkno ||
						w_one.offno != best.offno ||
						w_one.distance != best.distance)
					{
						bool		synced = false;

						for (int k = 0; k < tmp_clen; k++)
						{
							if (tmp_c_heap[k].blkno == w_one.blkno &&
								tmp_c_heap[k].offno == w_one.offno &&
								tmp_c_heap[k].distance == w_one.distance)
							{
								best = tmp_c_heap[k];
								synced = true;
								break;
							}
						}
						if (unlikely(!synced))
						{
							if (unlikely(!HnswLoadFastCandSlow(w_one.blkno, w_one.offno,
															   q, index, support,
															   canOptDistance, queryVec, optVecSize,
															   0.0, true, &best)))
								elog(ERROR, "failed to load upper layer candidate");
						}
						improved = true;
					}

					if (!tmp_c_on_stack)
						pfree(tmp_c_heap);
				}
			} while (improved);
		}

		hnsw_fast_visited_free(&upper_vh.tids);
		if (unlikely(async_batch != NULL))
			pfree(async_batch);
		if (unlikely(lm_max > lengthof(stack_unvisited)))
		{
			pfree(unvisited);
			pfree(unvisited_slots);
			pfree(cand_etups);
			pfree(cand_limits);
		}
	}

	*best_out = best;
}

bool
HnswSearchLayerFromEntryFastCands(char *base, HnswQuery * q, HnswElement entryPoint,
								  int ef, Relation index, HnswSupport * support, int m,
								  visited_hash * v, int64 *tuples,
								  HnswFastResultCand *inline_buf, int inline_cap,
								  HnswFastResultCand **fast_out, int *fast_count_out)
{
	bool		canOptDistance = false;
	const Vector *queryVec = NULL;
	Size		optVecSize = 0;
	Size		optPrefetchBytes = 0;
	HnswFastCand best;

	if (unlikely(index == NULL || ef <= 0 || entryPoint == NULL))
		return false;

	HnswInitOptDistanceParams(q, index, support, &canOptDistance, &queryVec,
							  &optVecSize, &optPrefetchBytes);

	HnswSearchLayerUpperDiskFast(q, entryPoint, index, support, m,
								 canOptDistance, queryVec, optVecSize, optPrefetchBytes,
								 &best);

	HnswSearchLayerDiskFastCore(base, q, NIL, &best, ef, 0, index, support, m,
								v, true, tuples,
								true, canOptDistance, queryVec, optVecSize, optPrefetchBytes,
								inline_buf, inline_cap, fast_out, fast_count_out);
	return true;
}
