/* Compact candidate HNSW search for on-disk indexes. */
#include "postgres.h"

#include "hnswio.h"
#include "hnswdistfilter.h"
#include "hnswsearch.h"
#include "lib/pairingheap.h"
#include "nodes/pg_list.h"
#include "storage/bufmgr.h"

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
		BlockNumber missing_blocks[HNSW_MAX_M * 2];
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
						if (res == 0) \
							slot_idxs[j] = st->needs_upgrade ? -1 : (st->l1_was_hot ? -(int32) (tier + 1U) : slot_idxs[j]); \
						else \
							st_sa++; \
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
	if (lc == 0 && optActive && doStepPrefetch && queryVec != NULL &&
		queryVec->dim >= HNSW_DIST_FILTER_MIN_DIM)
	{
		HnswDistFilterPrepareQuery(&sq,
								   index->rd_locator.dbOid,
								   index->rd_locator.relNumber,
								   (support->vectorDistance == HNSW_VECTOR_DISTANCE_L2),
								   support->isHalfvec,
								   queryVec);
		if (sq.active)
			hnsw_dist_filter_stats.queries++;
	}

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
