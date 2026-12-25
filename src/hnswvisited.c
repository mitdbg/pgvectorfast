/* Generation-stamped HNSW visited table and backend cache. */
#include "postgres.h"

#include "hnswvisited.h"
#include "utils/memdebug.h"
#include "utils/memutils.h"

#define HNSW_BACKEND_VISITED_MAX_CAP (524288U)	/* 2 MB u32 / 4 MB u64 retained per backend */
#define HNSW_VISITED_GROW_AT(cap) (((cap) * 25U) >> 5)

typedef struct HnswBackendVisitedCache
{
	uint64	   *slots;
	uint32		cap;
	uint16		gen;
	uint32	   *slots32;
	uint32		cap32;
	uint32		dirty_cap32;
	uint16		gen32;
	bool		prefer_u64;
	HnswFastVisited *owner;
}			HnswBackendVisitedCache;

static HnswBackendVisitedCache hnsw_backend_visited;

static void
HnswReleaseBackendVisitedCb(void *arg)
{
	HnswFastVisited *fv = arg;

	/* The scan may have moved to a private table since it borrowed the cache. */
	if (hnsw_backend_visited.owner == fv)
	{
		hnsw_backend_visited.owner = NULL;
		fv->slots = NULL;
		fv->slots32 = NULL;
	}
}

void
HnswAcquireScanVisited(HnswFastVisited *fv, MemoryContext scanCtx, MemoryContext tmpCtx,
					   MemoryContextCallback *cb)
{
	if (fv->alloc_ctx == NULL)
		fv->alloc_ctx = scanCtx;
	fv->count = 0;

	/* A scan with a private table keeps it across rescans. */
	if (fv->slots != NULL || fv->slots32 != NULL || hnsw_backend_visited.owner != NULL)
		return;

	hnsw_backend_visited.owner = fv;
	fv->on_stack = false;
	if (unlikely(hnsw_backend_visited.prefer_u64))
	{
		fv->slots = hnsw_backend_visited.slots;
		fv->slots32 = NULL;
		fv->mask = hnsw_backend_visited.cap > 0 ? hnsw_backend_visited.cap - 1 : 0;
		fv->grow_at = HNSW_VISITED_GROW_AT(hnsw_backend_visited.cap);
		fv->gen = hnsw_backend_visited.gen;
	}
	else
	{
		fv->slots = NULL;
		fv->slots32 = hnsw_backend_visited.slots32;
		fv->mask = hnsw_backend_visited.cap32 > 0 ? hnsw_backend_visited.cap32 - 1 : 0;
		fv->grow_at = HNSW_VISITED_GROW_AT(hnsw_backend_visited.cap32);
		fv->gen = hnsw_backend_visited.gen32;
	}

	cb->func = HnswReleaseBackendVisitedCb;
	cb->arg = fv;
	MemoryContextRegisterResetCallback(tmpCtx, cb);
}

void
HnswReleaseScanVisited(HnswFastVisited *fv)
{
	if (hnsw_backend_visited.owner == fv)
		HnswReleaseBackendVisitedCb(fv);
	else
	{
		if (fv->slots != NULL && !fv->on_stack)
			pfree(fv->slots);
		if (fv->slots32 != NULL)
			pfree(fv->slots32);
		fv->slots = NULL;
		fv->slots32 = NULL;
	}
	fv->mask = 0;
	fv->count = 0;
	fv->grow_at = 0;
}

static inline uint32
hnsw_next_pow2_u32(uint32 v)
{
	uint32		cap = 128;

	while (cap < v && cap < (1U << 24))
		cap <<= 1;
	return cap;
}

static inline uint32
hnsw_visited_next_cap(HnswFastVisited *fv, uint32 extra)
{
	uint32		old_cap = fv->mask + 1;
	uint32		new_cap = (old_cap >= 16384U && old_cap < 262144U) ? (old_cap << 2) : (old_cap << 1);

	while (HNSW_VISITED_GROW_AT(new_cap) < fv->count + extra && new_cap < (1U << 26))
		new_cap <<= 1;
	return new_cap;
}

static void
hnsw_fast_visited_grow_u32(HnswFastVisited *fv, uint32 extra)
{
	uint32		old_cap = fv->mask + 1;
	uint32		new_cap = hnsw_visited_next_cap(fv, extra);
	uint32	   *old_slots32 = fv->slots32;
	uint32	   *new_slots32;
	uint32		new_mask;
	uint16		gen = fv->gen;
	bool		was_backend_cache = (hnsw_backend_visited.owner == fv &&
									 hnsw_backend_visited.slots32 != NULL &&
									 old_slots32 == hnsw_backend_visited.slots32);
	bool		keep_backend_cache = was_backend_cache &&
									 !hnsw_backend_visited.prefer_u64 &&
									 new_cap <= HNSW_BACKEND_VISITED_MAX_CAP;
	MemoryContext ctx;

	/*
	 * Fast in-place promotion within the retained backend buffer via
	 * single-pass eviction rehash under the next 2-bit generation tag.
	 */
	if (was_backend_cache &&
		!hnsw_backend_visited.prefer_u64 &&
		new_cap <= hnsw_backend_visited.cap32 &&
		likely(hnsw_backend_visited.gen32 < HNSW_VISITED32_GEN_MAX))
	{
		uint16		next_gen = (uint16) (hnsw_backend_visited.gen32 + 1U);
		uint32		new_gen_prefix = (uint32) next_gen << HNSW_VISITED32_GEN_SHIFT;

		hnsw_backend_visited.gen32 = next_gen;
		if (new_cap > hnsw_backend_visited.dirty_cap32)
			hnsw_backend_visited.dirty_cap32 = new_cap;
		new_mask = new_cap - 1;

		for (uint32 i = 0; i < old_cap; i++)
		{
			uint32		val = old_slots32[i];

			if ((val >> HNSW_VISITED32_GEN_SHIFT) != gen)
				continue;

			old_slots32[i] = 0;
			val &= HNSW_VISITED32_TID_MASK;
			for (;;)
			{
				uint32		blkno = val >> HNSW_VISITED32_OFF_BITS;
				uint32		offno = val & HNSW_VISITED32_OFF_MASK;
				uint64		tid48 = ((uint64) blkno << 16) | (uint64) offno;
				uint32		pos = hnsw_hash_tid48(tid48) & new_mask;
				uint32		displaced;

				while ((old_slots32[pos] >> HNSW_VISITED32_GEN_SHIFT) == next_gen)
					pos = (pos + 1) & new_mask;

				displaced = old_slots32[pos];
				old_slots32[pos] = new_gen_prefix | val;
				if (pos > i && pos < old_cap && (displaced >> HNSW_VISITED32_GEN_SHIFT) == gen)
				{
					val = displaced & HNSW_VISITED32_TID_MASK;
					continue;
				}
				break;
			}
		}

		fv->mask = new_mask;
		fv->grow_at = HNSW_VISITED_GROW_AT(new_cap);
		fv->gen = next_gen;
		return;
	}

	if (keep_backend_cache)
		ctx = TopMemoryContext;
	else
	{
		ctx = fv->alloc_ctx != NULL ? fv->alloc_ctx : CurrentMemoryContext;
		fv->alloc_ctx = ctx;
	}

	new_slots32 = (uint32 *) MemoryContextAllocZero(ctx, (Size) new_cap * sizeof(uint32));
	new_mask = new_cap - 1;

	{
		uint32		new_gen_prefix = 1U << HNSW_VISITED32_GEN_SHIFT;

		for (uint32 i = 0; i < old_cap; i++)
		{
			uint32		val = old_slots32[i];

			if ((val >> HNSW_VISITED32_GEN_SHIFT) == gen)
			{
				uint32		tid30 = val & HNSW_VISITED32_TID_MASK;
				uint32		blkno = tid30 >> HNSW_VISITED32_OFF_BITS;
				uint32		offno = tid30 & HNSW_VISITED32_OFF_MASK;
				uint64		tid48 = ((uint64) blkno << 16) | (uint64) offno;
				uint32		pos = hnsw_hash_tid48(tid48) & new_mask;

				while (new_slots32[pos] != 0)
					pos = (pos + 1) & new_mask;
				new_slots32[pos] = new_gen_prefix | tid30;
			}
		}
	}

	fv->slots = NULL;
	fv->slots32 = new_slots32;
	fv->mask = new_mask;
	fv->grow_at = HNSW_VISITED_GROW_AT(new_cap);
	fv->gen = 1;
	fv->on_stack = false;

	if (keep_backend_cache)
	{
		hnsw_backend_visited.slots32 = new_slots32;
		hnsw_backend_visited.cap32 = new_cap;
		hnsw_backend_visited.dirty_cap32 = new_cap;
		hnsw_backend_visited.gen32 = 1;
		pfree(old_slots32);
	}
	else if (hnsw_backend_visited.owner == fv)
		hnsw_backend_visited.owner = NULL;
	else
		pfree(old_slots32);
}

static void
hnsw_fast_visited_grow_u64(HnswFastVisited *fv, uint32 extra)
{
	uint32		old_cap = fv->mask + 1;
	uint32		new_cap = hnsw_visited_next_cap(fv, extra);
	uint64	   *new_slots;
	uint64	   *old_slots = fv->slots;
	uint32		new_mask;
	uint16		gen = fv->gen;
	bool		was_backend_cache = hnsw_backend_visited.owner == fv;
	bool		keep_backend_cache = was_backend_cache && new_cap <= HNSW_BACKEND_VISITED_MAX_CAP;
	MemoryContext ctx;

	/*
	 * Fast in-place promotion within the retained 4 MB backend buffer via
	 * single-pass eviction rehash under a new generation tag.
	 */
	if (was_backend_cache &&
		hnsw_backend_visited.slots != NULL &&
		old_slots == hnsw_backend_visited.slots &&
		new_cap <= hnsw_backend_visited.cap &&
		likely(hnsw_backend_visited.gen < UINT16_MAX))
	{
		uint16		next_gen = (uint16) (hnsw_backend_visited.gen + 1U);
		uint64		new_gen_prefix = (uint64) next_gen << 48;

		hnsw_backend_visited.gen = next_gen;
		new_mask = new_cap - 1;

		for (uint32 i = 0; i < old_cap; i++)
		{
			uint64		val = old_slots[i];

			if ((uint16) (val >> 48) != gen)
				continue;

			old_slots[i] = 0;
			val &= UINT64CONST(0x0000ffffffffffff);
			for (;;)
			{
				uint32		pos = hnsw_hash_tid48(val) & new_mask;
				uint64		displaced;

				while ((uint16) (old_slots[pos] >> 48) == next_gen)
					pos = (pos + 1) & new_mask;

				displaced = old_slots[pos];
				old_slots[pos] = new_gen_prefix | val;
				if (pos > i && pos < old_cap && (uint16) (displaced >> 48) == gen)
				{
					val = displaced & UINT64CONST(0x0000ffffffffffff);
					continue;
				}
				break;
			}
		}

		fv->mask = new_mask;
		fv->grow_at = HNSW_VISITED_GROW_AT(new_cap);
		fv->gen = next_gen;
		return;
	}

	if (keep_backend_cache)
		ctx = TopMemoryContext;
	else
	{
		ctx = fv->alloc_ctx != NULL ? fv->alloc_ctx : CurrentMemoryContext;
		fv->alloc_ctx = ctx;
	}

	new_slots = (uint64 *) MemoryContextAllocZero(ctx, (Size) new_cap * sizeof(uint64));
	new_mask = new_cap - 1;

	for (uint32 i = 0; i < old_cap; i++)
	{
		uint64		val = old_slots[i];

		if ((uint16) (val >> 48) == gen)
		{
			uint64		tid48 = val & UINT64CONST(0x0000ffffffffffff);
			uint32		pos = hnsw_hash_tid48(tid48) & new_mask;

			while (new_slots[pos] != 0)
				pos = (pos + 1) & new_mask;
			new_slots[pos] = val;
		}
	}

	fv->slots = new_slots;
	fv->mask = new_mask;
	fv->grow_at = HNSW_VISITED_GROW_AT(new_cap);
	fv->gen = gen;

	if (keep_backend_cache)
	{
		hnsw_backend_visited.slots = new_slots;
		hnsw_backend_visited.cap = new_cap;
		hnsw_backend_visited.gen = gen;
		fv->on_stack = false;
		pfree(old_slots);
	}
	else if (was_backend_cache)
		hnsw_backend_visited.owner = NULL;
	else if (!fv->on_stack)
		pfree(old_slots);
	else
		fv->on_stack = false;
}

pg_noinline void
hnsw_fast_visited_grow(HnswFastVisited *fv, uint32 extra)
{
	if (likely(fv->slots32 != NULL))
		hnsw_fast_visited_grow_u32(fv, extra);
	else
		hnsw_fast_visited_grow_u64(fv, extra);
}

/*
 * Promote a compact 32-bit visited table to full 64-bit slots when a TID
 * exceeds 21-bit block numbers (>= 16 GiB relation) or 9-bit offsets.
 * Preserving slot indices keeps fv->mask and caller-computed buckets valid.
 */
pg_noinline void
hnsw_fast_visited_promote_u64(HnswFastVisited *fv)
{
	uint32		cap = fv->mask + 1;
	uint32	   *old_slots32 = fv->slots32;
	uint16		old_gen32 = fv->gen;
	bool		was_backend_cache = (hnsw_backend_visited.owner == fv &&
									 hnsw_backend_visited.slots32 != NULL &&
									 old_slots32 == hnsw_backend_visited.slots32);
	bool		keep_backend_cache = was_backend_cache && cap <= HNSW_BACKEND_VISITED_MAX_CAP;
	MemoryContext ctx;
	uint64	   *new_slots;
	uint16		new_gen = 1;
	uint64		new_prefix = (uint64) new_gen << 48;

	Assert(old_slots32 != NULL);

	if (keep_backend_cache)
		ctx = TopMemoryContext;
	else
	{
		ctx = fv->alloc_ctx != NULL ? fv->alloc_ctx : CurrentMemoryContext;
		fv->alloc_ctx = ctx;
	}

	new_slots = (uint64 *) MemoryContextAllocZero(ctx, (Size) cap * sizeof(uint64));

	for (uint32 i = 0; i < cap; i++)
	{
		uint32		v32 = old_slots32[i];

		if ((v32 >> HNSW_VISITED32_GEN_SHIFT) == old_gen32)
		{
			uint32		tid30 = v32 & HNSW_VISITED32_TID_MASK;
			uint32		blkno = tid30 >> HNSW_VISITED32_OFF_BITS;
			uint32		offno = tid30 & HNSW_VISITED32_OFF_MASK;
			uint64		tid48 = ((uint64) blkno << 16) | (uint64) offno;

			new_slots[i] = new_prefix | tid48;
		}
	}

	fv->slots = new_slots;
	fv->slots32 = NULL;
	fv->gen = new_gen;
	fv->on_stack = false;

	if (was_backend_cache)
	{
		hnsw_backend_visited.prefer_u64 = true;
		pfree(hnsw_backend_visited.slots32);
		hnsw_backend_visited.slots32 = NULL;
		hnsw_backend_visited.cap32 = 0;
		hnsw_backend_visited.dirty_cap32 = 0;
		hnsw_backend_visited.gen32 = 0;

		if (keep_backend_cache)
		{
			if (hnsw_backend_visited.slots != NULL)
				pfree(hnsw_backend_visited.slots);
			hnsw_backend_visited.slots = new_slots;
			hnsw_backend_visited.cap = cap;
			hnsw_backend_visited.gen = new_gen;
		}
		else
			hnsw_backend_visited.owner = NULL;
	}
	else
		pfree(old_slots32);
}

void
hnsw_fast_visited_init(HnswFastVisited *fv, int ef, int m,
					   uint64 *stack_buf, uint32 stack_cap)
{
	uint32		min_cap = (uint32) Max((Size) ef * m * 4, (Size) 128);
	uint32		desired = hnsw_next_pow2_u32(min_cap);

	if (hnsw_backend_visited.owner == fv)
	{
		if (!hnsw_backend_visited.prefer_u64 && hnsw_backend_visited.slots32 != NULL)
		{
			if (desired <= hnsw_backend_visited.cap32)
			{
				uint16		next_gen;

				if (unlikely(hnsw_backend_visited.gen32 >= HNSW_VISITED32_GEN_MAX))
				{
					memset(hnsw_backend_visited.slots32, 0,
						   (Size) hnsw_backend_visited.dirty_cap32 * sizeof(uint32));
					next_gen = 1;
					hnsw_backend_visited.dirty_cap32 = desired;
				}
				else
				{
					next_gen = (uint16) (hnsw_backend_visited.gen32 + 1U);
					if (desired > hnsw_backend_visited.dirty_cap32)
						hnsw_backend_visited.dirty_cap32 = desired;
				}

				hnsw_backend_visited.gen32 = next_gen;
				fv->slots = NULL;
				fv->slots32 = hnsw_backend_visited.slots32;
				fv->mask = desired - 1;
				fv->grow_at = HNSW_VISITED_GROW_AT(desired);
				fv->gen = next_gen;
				fv->count = 0;
				fv->on_stack = false;
				return;
			}
			if (desired <= HNSW_BACKEND_VISITED_MAX_CAP)
			{
				uint32	   *new_slots32 = (uint32 *) MemoryContextAllocZero(TopMemoryContext,
																		  (Size) desired * sizeof(uint32));
				uint32	   *old_slots32 = hnsw_backend_visited.slots32;

				hnsw_backend_visited.slots32 = new_slots32;
				hnsw_backend_visited.cap32 = desired;
				hnsw_backend_visited.dirty_cap32 = desired;
				hnsw_backend_visited.gen32 = 1;
				fv->slots = NULL;
				fv->slots32 = new_slots32;
				fv->mask = desired - 1;
				fv->grow_at = HNSW_VISITED_GROW_AT(desired);
				fv->gen = 1;
				fv->count = 0;
				fv->on_stack = false;
				pfree(old_slots32);
				return;
			}
			HnswReleaseBackendVisitedCb(fv);
		}
		else if (hnsw_backend_visited.prefer_u64 && hnsw_backend_visited.slots != NULL)
		{
			if (desired <= hnsw_backend_visited.cap)
			{
				uint16		next_gen;

				if (unlikely(hnsw_backend_visited.gen >= 0xfff0U))
				{
					memset(hnsw_backend_visited.slots, 0,
						   (Size) hnsw_backend_visited.cap * sizeof(uint64));
					next_gen = 1;
				}
				else
					next_gen = (uint16) (hnsw_backend_visited.gen + 1U);

				hnsw_backend_visited.gen = next_gen;
				fv->slots = hnsw_backend_visited.slots;
				fv->slots32 = NULL;
				fv->mask = desired - 1;
				fv->grow_at = HNSW_VISITED_GROW_AT(desired);
				fv->gen = next_gen;
				fv->count = 0;
				fv->on_stack = false;
				return;
			}
			if (desired <= HNSW_BACKEND_VISITED_MAX_CAP)
			{
				uint64	   *new_slots = (uint64 *) MemoryContextAllocZero(TopMemoryContext,
																		(Size) desired * sizeof(uint64));
				uint64	   *old_slots = hnsw_backend_visited.slots;

				hnsw_backend_visited.slots = new_slots;
				hnsw_backend_visited.cap = desired;
				hnsw_backend_visited.gen = 1;
				fv->slots = new_slots;
				fv->slots32 = NULL;
				fv->mask = desired - 1;
				fv->grow_at = HNSW_VISITED_GROW_AT(desired);
				fv->gen = 1;
				fv->count = 0;
				fv->on_stack = false;
				pfree(old_slots);
				return;
			}
			HnswReleaseBackendVisitedCb(fv);
		}
	}
	else if (fv->slots32 != NULL)
	{
		uint32		cur_cap = fv->mask + 1;

		if (cur_cap >= desired)
		{
			if (fv->gen >= HNSW_VISITED32_GEN_MAX)
			{
				memset(fv->slots32, 0, (Size) cur_cap * sizeof(uint32));
				fv->gen = 1;
			}
			else
				fv->gen++;
			fv->count = 0;
			return;
		}

		pfree(fv->slots32);
		fv->slots32 = NULL;
	}
	else if (fv->slots != NULL)
	{
		uint32		cur_cap = fv->mask + 1;

		if (cur_cap >= desired)
		{
			fv->gen++;
			if (unlikely(fv->gen == 0))
			{
				memset(fv->slots, 0, (Size) cur_cap * sizeof(uint64));
				fv->gen = 1;
			}
			fv->count = 0;
			return;
		}

		if (!fv->on_stack)
			pfree(fv->slots);

		fv->slots = NULL;
	}

	if (stack_buf != NULL && stack_cap >= desired)
	{
		HnswReleaseBackendVisitedCb(fv);
		memset(stack_buf, 0, (Size) desired * sizeof(uint64));
		fv->slots = stack_buf;
		fv->slots32 = NULL;
		fv->mask = desired - 1;
		fv->grow_at = HNSW_VISITED_GROW_AT(desired);
		fv->gen = 1;
		fv->count = 0;
		fv->on_stack = true;
		if (fv->alloc_ctx == NULL)
			fv->alloc_ctx = CurrentMemoryContext;
		return;
	}

	if (hnsw_backend_visited.owner == fv && desired <= HNSW_BACKEND_VISITED_MAX_CAP)
	{
		if (unlikely(hnsw_backend_visited.prefer_u64))
		{
			uint64	   *new_slots = (uint64 *) MemoryContextAllocZero(TopMemoryContext,
																	(Size) desired * sizeof(uint64));

			hnsw_backend_visited.slots = new_slots;
			hnsw_backend_visited.cap = desired;
			hnsw_backend_visited.gen = 1;
			fv->slots = new_slots;
			fv->slots32 = NULL;
		}
		else
		{
			uint32	   *new_slots32 = (uint32 *) MemoryContextAllocZero(TopMemoryContext,
																	  (Size) desired * sizeof(uint32));

			hnsw_backend_visited.slots32 = new_slots32;
			hnsw_backend_visited.cap32 = desired;
			hnsw_backend_visited.dirty_cap32 = desired;
			hnsw_backend_visited.gen32 = 1;
			fv->slots = NULL;
			fv->slots32 = new_slots32;
		}
		fv->mask = desired - 1;
		fv->grow_at = HNSW_VISITED_GROW_AT(desired);
		fv->gen = 1;
		fv->count = 0;
		fv->on_stack = false;
		return;
	}
	else if (hnsw_backend_visited.owner == fv)
		HnswReleaseBackendVisitedCb(fv);

	{
		MemoryContext ctx = fv->alloc_ctx != NULL ? fv->alloc_ctx : CurrentMemoryContext;

		fv->alloc_ctx = ctx;
		if (unlikely(hnsw_backend_visited.prefer_u64))
		{
			fv->slots = (uint64 *) MemoryContextAllocZero(ctx, (Size) desired * sizeof(uint64));
			fv->slots32 = NULL;
		}
		else
		{
			fv->slots = NULL;
			fv->slots32 = (uint32 *) MemoryContextAllocZero(ctx, (Size) desired * sizeof(uint32));
		}
		fv->mask = desired - 1;
		fv->grow_at = HNSW_VISITED_GROW_AT(desired);
		fv->gen = 1;
		fv->count = 0;
		fv->on_stack = false;
	}
}
