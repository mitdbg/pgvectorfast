/* Visited sets for HNSW traversal. */
#ifndef HNSWVISITED_H
#define HNSWVISITED_H

#include "postgres.h"

#include "storage/itemptr.h"
#include "utils/memutils.h"

#define HNSW_VISITED32_BLK_BITS		21
#define HNSW_VISITED32_OFF_BITS		9
#define HNSW_VISITED32_GEN_SHIFT	30
#define HNSW_VISITED32_GEN_MAX		3U
#define HNSW_VISITED32_MAX_BLK		(1U << HNSW_VISITED32_BLK_BITS)
#define HNSW_VISITED32_MAX_OFF		(1U << HNSW_VISITED32_OFF_BITS)
#define HNSW_VISITED32_OFF_MASK		(HNSW_VISITED32_MAX_OFF - 1U)
#define HNSW_VISITED32_TID_MASK		((1U << HNSW_VISITED32_GEN_SHIFT) - 1U)

typedef struct HnswFastVisited
{
	uint64	   *slots;
	uint32	   *slots32;
	uint32		mask;			/* capacity - 1 (power of 2), 0 if uninitialized */
	uint32		count;			/* entries inserted in current generation */
	uint32		grow_at;		/* resize threshold */
	MemoryContext alloc_ctx;	/* context owning heap slots */
	uint16		gen;			/* active generation tag (1..65535 u64, 1..3 u32) */
	bool		on_stack;		/* true if slots points to stack buffer */
}			HnswFastVisited;

void		HnswAcquireScanVisited(HnswFastVisited *fv, MemoryContext scanCtx, MemoryContext tmpCtx, MemoryContextCallback *cb);
void		HnswReleaseScanVisited(HnswFastVisited *fv);

extern __attribute__((visibility("hidden"))) pg_noinline void
hnsw_fast_visited_grow(HnswFastVisited *fv, uint32 extra);
extern __attribute__((visibility("hidden"))) pg_noinline void
hnsw_fast_visited_promote_u64(HnswFastVisited *fv);
extern __attribute__((visibility("hidden"))) void
hnsw_fast_visited_init(HnswFastVisited *fv, int ef, int m,
					   uint64 *stack_buf, uint32 stack_cap);

static inline bool
hnsw_visited32_fits(uint32 blkno, uint32 offno)
{
	return ((blkno >> HNSW_VISITED32_BLK_BITS) | (offno >> HNSW_VISITED32_OFF_BITS)) == 0;
}

static inline uint32
hnsw_visited32_pack(uint32 gen32, uint32 blkno, uint32 offno)
{
	return (gen32 << HNSW_VISITED32_GEN_SHIFT) | (blkno << HNSW_VISITED32_OFF_BITS) | offno;
}

static inline void
hnsw_fast_visited_free(HnswFastVisited *fv)
{
	if (fv->slots32 != NULL)
	{
		pfree(fv->slots32);
		fv->slots32 = NULL;
	}
	if (fv->slots != NULL && !fv->on_stack)
		pfree(fv->slots);
	fv->slots = NULL;
}

static inline uint32
hnsw_hash_tid48(uint64 tid48)
{
	uint64		h = tid48 ^ (tid48 >> 25);

	h *= UINT64CONST(0xbf58476d1ce4e5b9);
	return (uint32) (h ^ (h >> 31));
}

static inline bool
hnsw_fast_visited_insert(HnswFastVisited *fv, BlockNumber blkno, OffsetNumber offno)
{
	uint64		tid48 = ((uint64) blkno << 16) | (uint64) offno;

	if (unlikely(fv->count >= fv->grow_at))
		hnsw_fast_visited_grow(fv, 1);

	if (likely(fv->slots32 != NULL))
	{
		if (unlikely(!hnsw_visited32_fits(blkno, offno)))
			hnsw_fast_visited_promote_u64(fv);
		else
		{
			uint32		gen32 = fv->gen;
			uint32		target32 = hnsw_visited32_pack(gen32, blkno, offno);
			uint32	   *slots32 = fv->slots32;
			uint32		mask = fv->mask;
			uint32		pos = hnsw_hash_tid48(tid48) & mask;

			for (;;)
			{
				uint32		cur = slots32[pos];

				if (cur == target32)
					return true;
				if ((cur >> HNSW_VISITED32_GEN_SHIFT) != gen32)
				{
					slots32[pos] = target32;
					fv->count++;
					return false;
				}
				pos = (pos + 1) & mask;
			}
		}
	}

	{
		uint64		target = ((uint64) fv->gen << 48) | tid48;
		uint64	   *slots = fv->slots;
		uint32		mask = fv->mask;
		uint32		pos = hnsw_hash_tid48(tid48) & mask;

		for (;;)
		{
			uint64		cur = slots[pos];

			if (cur == target)
				return true;
			if ((uint16) (cur >> 48) != fv->gen)
			{
				slots[pos] = target;
				fv->count++;
				return false;
			}
			pos = (pos + 1) & mask;
		}
	}
}

#endif							/* HNSWVISITED_H */
