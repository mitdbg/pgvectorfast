/*
 * Unified MorphCache Cache for pgvectorfast HNSW layer-0 search.
 *
 * Implements:
 *   - 2-choice 16-way AVX2 HashDir (~92% load, ~0% conflicts)
 *   - Byte-packed variable-length log-structured MorphCache (0B fragmentation)
 *   - Tail-sweep CLOCK rescue + pressure-driven L2->L1 & cold-Adj demotion
 *   - Exact lossless Elias-Fano layer-0 neighbor TID compression (tzcnt decode)
 *   - Lock-free reads with tail_off guard-band + blk_gen write coherence
 */
#include "postgres.h"

#include <math.h>

#include "calico_internal.h"
#include "hnswmorphcache.h"
#include "miscadmin.h"

StaticAssertDecl(sizeof(HnswMorphCacheDirSet) == 256,
				 "HnswMorphCacheDirSet must occupy four 64B cache lines");
StaticAssertDecl(sizeof(HnswMorphCacheRecHdr) == 40,
				 "HnswMorphCacheRecHdr must be 40 bytes");
StaticAssertDecl(sizeof(HnswMorphCacheAdjHdr) == 6,
				 "HnswMorphCacheAdjHdr must be 6 bytes");

HnswMorphCacheStats hnsw_morphcache_stats = {0};

void
HnswMorphCacheInitLayoutLocked(int dim, bool need_zero)
{
	HnswMorphCacheCtrl *ctrl = hnsw_morphcache_ctrl;
	Size		bulk = hnsw_dist_filter_bulk_bytes;
	int			eff_dim = (dim >= HNSW_DIST_FILTER_MIN_DIM && dim <= HNSW_DIST_FILTER_MAX_DIM) ? dim : 1024;
	uint32		l1_res_bytes = HnswMorphCacheTierResBytes(eff_dim, HNSW_MORPHCACHE_TIER_L1);
	uint32		min_rec = (uint32) sizeof(HnswMorphCacheRecHdr) +
		((eff_dim <= 384) ? 0U : (uint32) HnswMorphCacheTopPayloadBytes(eff_dim)) + l1_res_bytes;
	Size		est_rec;
	Size		target_slots;
	uint32		dir_sets;
	Size		dir_bytes;
	Size		max_dir_bytes;
	Size		ring_off;
	uint64		ring_cap;
	uint64		guard;

	/*
	 * On dynamic runtime switch from a previously active layout, zero the bulk
	 * arena + 4KB SIMD guard tail. On initial boot from UNINIT, skip memset so
	 * demand-zeroed anonymous shared memory only faults pages as head_off grows.
	 */
	if (need_zero)
		memset(hnsw_dist_filter_bulk_base, 0, bulk + (Size) HNSW_MORPHCACHE_TAIL_GUARD_BYTES);

	/*
	 * Size 2-choice 16-way HashDir for ~1.15x typical live density (slightly
	 * higher slot density for dim >= 512 where adaptive Q50/Q25 sub-bit records
	 * pack more nodes per MB), capped at bulk / 6 (~16.7%) so the MorphCache
	 * always keeps >= 83% of the arena and never starves L1 working sets.
	 */
	if (eff_dim >= 512)
		est_rec = (Size) Max(96U, Min(300U, (min_rec * 85U) / 100U + 20U));
	else
		est_rec = (Size) Max(96U, Min(328U, min_rec + 24U));
	target_slots = (bulk * 115ULL) / ((est_rec + 18ULL) * 100ULL);
	dir_sets = (uint32) Max(16ULL, target_slots / (Size) HNSW_MORPHCACHE_DIR_WAYS);
	max_dir_bytes = bulk / 6U;
	if ((Size) dir_sets * sizeof(HnswMorphCacheDirSet) > max_dir_bytes)
		dir_sets = (uint32) Max(4ULL, max_dir_bytes / sizeof(HnswMorphCacheDirSet));

	dir_bytes = (Size) dir_sets * sizeof(HnswMorphCacheDirSet);
	ring_off = (dir_bytes + 63U) & ~(Size) 63U;
	if (ring_off >= bulk)
	{
		ctrl->dir_sets = 0;
		ctrl->ring_cap = 0;
		return;
	}
	ring_cap = (uint64) ((bulk - ring_off) & ~(Size) 63U);
	guard = Min(UINT64CONST(65536), ring_cap >> 3);
	guard &= ~UINT64CONST(63);
	if (guard < 4096 && ring_cap >= 16384)
		guard = 4096;

	ctrl->dir_sets = dir_sets;
	ctrl->configured_dim = (uint32) eff_dim;
	ctrl->ring_offset = ring_off;
	ctrl->ring_cap = ring_cap;
	ctrl->guard_bytes = guard;
	ctrl->sweep_off = 0;
	pg_atomic_write_u64(&ctrl->head_off, 0);
	pg_atomic_write_u64(&ctrl->tail_off, 0);
	pg_atomic_write_u32(&ctrl->ewma_code_hit_q16, 0);
	pg_atomic_write_u32(&ctrl->ewma_adj_hit_q16, 65536);
	pg_atomic_write_u32(&ctrl->target_tier, HNSW_MORPHCACHE_TIER_L1);
	pg_atomic_write_u32(&ctrl->avg_adj_bytes, 120);
	pg_atomic_write_u32(&ctrl->ring_wrapped, 0);
	pg_atomic_write_u64(&ctrl->queries_completed, 0);

	/* Initialize stateless noise-vs-gap policy state */
	memset(&ctrl->util, 0, sizeof(HnswMorphCacheUtilityState));
	ctrl->util.ewma_code_probes = 1200.0;
}

/* ============================================================================
 * Elias-Fano Exact Layer-0 Neighbor TID Codec (adaptive off_shift + tzcnt)
 * ============================================================================ */

static inline void
HnswMorphCacheWriteBits(uint8 *buf, uint64 bit_pos, uint64 val, uint8 nbits)
{
	uint64		byte_idx = bit_pos >> 3;
	uint8		bit_off = (uint8) (bit_pos & 7U);
	uint64		cur = 0;

	(void) nbits;
	memcpy(&cur, buf + byte_idx, sizeof(uint64));
	cur |= (val << bit_off);
	memcpy(buf + byte_idx, &cur, sizeof(uint64));
}

static inline uint64
HnswMorphCacheReadBits(const uint8 *buf, uint64 bit_pos, uint8 nbits, uint64 mask)
{
	uint64		byte_idx = bit_pos >> 3;
	uint8		bit_off = (uint8) (bit_pos & 7U);
	uint64		raw;

	(void) nbits;
	memcpy(&raw, buf + byte_idx, sizeof(uint64));
	return (raw >> bit_off) & mask;
}

uint32
HnswMorphCacheEncodeAdjEF(const uint64 *tids48_in, int count, uint16 nb_gen16,
					uint8 *out_buf, uint32 out_cap)
{
	uint64		sorted[HNSW_MAX_M * 2];
	uint64		keys[HNSW_MAX_M * 2];
	uint32		max_off_m1 = 0;
	uint8		off_shift = 0;
	uint64		max_u;
	uint64		avg;
	uint8		low_bits = 0;
	uint64		low_mask;
	uint64		max_hi;
	uint32		upper_bits;
	uint32		upper_bytes;
	uint32		lower_bytes;
	uint32		total_bytes;
	HnswMorphCacheAdjHdr hdr;
	uint8	   *upper_ptr;
	uint8	   *lower_ptr;

	if (count <= 0 || count > HNSW_MAX_M * 2)
		return 0;

	/* Small insertion sort on tid48 = (blkno << 16) | offno */
	for (int i = 0; i < count; i++)
	{
		uint64		k = tids48_in[i];
		int			j = i;

		while (j > 0 && sorted[j - 1] > k)
		{
			sorted[j] = sorted[j - 1];
			j--;
		}
		sorted[j] = k;
	}

	for (int i = 0; i < count; i++)
	{
		uint32		offno = (uint32) (sorted[i] & 0xFFFFU);

		if (unlikely(offno == 0))
			return 0;
		if (offno - 1U > max_off_m1)
			max_off_m1 = offno - 1U;
	}

	if (max_off_m1 > 0)
		off_shift = (uint8) (32 - __builtin_clz(max_off_m1));

	for (int i = 0; i < count; i++)
	{
		uint64		blk = sorted[i] >> 16;
		uint64		off_m1 = (sorted[i] & 0xFFFFU) - 1ULL;

		keys[i] = (blk << off_shift) | off_m1;
	}

	max_u = keys[count - 1];
	avg = max_u / (uint64) count;
	if (avg > 0)
	{
		low_bits = (uint8) (63 - __builtin_clzll(avg));
		if (low_bits > 44)
			low_bits = 44;
	}

	max_hi = max_u >> low_bits;
	upper_bits = (uint32) (max_hi + (uint64) count);
	upper_bytes = (upper_bits + 7U) >> 3;
	lower_bytes = (uint32) ((((uint64) count * (uint64) low_bits) + 7ULL) >> 3);
	total_bytes = (uint32) sizeof(HnswMorphCacheAdjHdr) + upper_bytes + lower_bytes;

	/* Need 8B scratch tail for unaligned 64-bit bit-writes/reads */
	if (unlikely(total_bytes + 8U > out_cap || upper_bytes > 0xFFFFU))
		return 0;

	hdr.upper_bytes = (uint16) upper_bytes;
	hdr.nb_gen16 = nb_gen16;
	hdr.off_shift = off_shift;
	hdr.low_bits = low_bits;
	memcpy(out_buf, &hdr, sizeof(HnswMorphCacheAdjHdr));

	upper_ptr = out_buf + sizeof(HnswMorphCacheAdjHdr);
	lower_ptr = upper_ptr + upper_bytes;
	memset(upper_ptr, 0, (Size) (upper_bytes + lower_bytes + 8U));

	low_mask = (low_bits > 0) ? ((UINT64CONST(1) << low_bits) - UINT64CONST(1)) : UINT64CONST(0);

	for (int i = 0; i < count; i++)
	{
		uint64		u = keys[i];
		uint64		hi = u >> low_bits;
		uint64		upos = hi + (uint64) i;

		upper_ptr[upos >> 3] |= (uint8) (1U << (upos & 7U));
		if (low_bits > 0)
			HnswMorphCacheWriteBits(lower_ptr, (uint64) i * (uint64) low_bits,
							  u & low_mask, low_bits);
	}

	return total_bytes;
}

int
HnswMorphCacheDecodeAdjEF(const uint8 *adj_buf, uint32 adj_avail, int count,
					uint64 *tids48_out, uint16 *nb_gen16_out)
{
	HnswMorphCacheAdjHdr hdr;
	uint32		upper_bytes;
	uint32		lower_bytes;
	uint8		off_shift;
	uint8		low_bits;
	uint64		low_mask;
	uint64		off_mask;
	const uint8 *upper_ptr;
	const uint8 *lower_ptr;
	int			idx = 0;
	uint32		byte_off = 0;

	if (unlikely(count <= 0 || count > HNSW_MAX_M * 2 || adj_avail < sizeof(HnswMorphCacheAdjHdr)))
		return -1;

	memcpy(&hdr, adj_buf, sizeof(HnswMorphCacheAdjHdr));
	if (nb_gen16_out != NULL)
		*nb_gen16_out = hdr.nb_gen16;
	upper_bytes = (uint32) hdr.upper_bytes;
	off_shift = hdr.off_shift;
	low_bits = hdr.low_bits;
	if (unlikely(off_shift > 16 || low_bits > 44))
		return -1;

	lower_bytes = (uint32) ((((uint64) count * (uint64) low_bits) + 7ULL) >> 3);
	if (unlikely((uint32) sizeof(HnswMorphCacheAdjHdr) + upper_bytes + lower_bytes > adj_avail))
		return -1;

	upper_ptr = adj_buf + sizeof(HnswMorphCacheAdjHdr);
	lower_ptr = upper_ptr + upper_bytes;
	low_mask = (low_bits > 0) ? ((UINT64CONST(1) << low_bits) - UINT64CONST(1)) : UINT64CONST(0);
	off_mask = (off_shift > 0) ? ((UINT64CONST(1) << off_shift) - UINT64CONST(1)) : UINT64CONST(0);

	while (byte_off < upper_bytes && idx < count)
	{
		uint64		word = 0;
		uint32		rem = upper_bytes - byte_off;
		uint64		bit_base = (uint64) byte_off << 3;

		if (likely(rem >= 8))
			memcpy(&word, upper_ptr + byte_off, 8);
		else
			memcpy(&word, upper_ptr + byte_off, rem);

		while (word != 0 && idx < count)
		{
			int			tz = __builtin_ctzll(word);
			uint64		hi = (bit_base + (uint64) tz) - (uint64) idx;
			uint64		lo = (low_bits > 0)
				? HnswMorphCacheReadBits(lower_ptr, (uint64) idx * (uint64) low_bits, low_bits, low_mask)
				: UINT64CONST(0);
			uint64		u = (hi << low_bits) | lo;
			uint64		blk = u >> off_shift;
			uint64		offno = (u & off_mask) + 1ULL;

			tids48_out[idx++] = (blk << 16) | offno;
			word &= (word - 1ULL);
		}
		byte_off += 8;
	}

	return (idx == count) ? idx : -1;
}

/* ============================================================================
 * Lock-Free Record Reads (tail_off + blk_gen coherence)
 * ============================================================================ */

bool
HnswMorphCacheLookupEval(HnswDistFilterQuery *sq,
				   const HnswMorphCacheDirHit *dir_hit,
				   BlockNumber blkno, OffsetNumber offno,
				   float cutoff_dist, bool have_cutoff,
				   HnswMorphCacheEvalOut *out)
{
	HnswMorphCacheCtrl *ctrl = hnsw_morphcache_ctrl;
	uint64		meta = dir_hit->meta;
	uint64		ring_off = HnswMorphCacheMetaOff(meta);
	uint32		rec_bytes = HnswMorphCacheMetaRecBytes(meta);
	uint64		ring_cap = ctrl->ring_cap;
	uint64		tail_before;
	uint64		tail_after;
	uint64		phys;
	uint32		max_l1_bytes;
	uint32		copy_bytes;
	/* +64B slack past payload guarantees masked AVX2 32B over-reads stay in-bounds */
	uint8		local_buf[sizeof(HnswMorphCacheRecHdr) + 4 + HNSW_SPECTRAL_MAX_TOP_BYTES + HNSW_DIST_FILTER_BIT_BYTES + 64];
	const HnswMorphCacheRecHdr *hdr;
	uint32		fw;
	uint8		sp_flags;
	uint8		rec_tier;
	uint8		rec_pca_blocks;
	bool		rec_block0_i8;
	uint8		ep8;
	uint16		basis_epoch = 0;
	uint64		cur_gen;
	uint32		l1_sec_bytes;
	uint32		extra_off;
	float		half_norm2_x;
	float		dot_x_mu;
	float		norm2_res;
	const uint8 *l1_ptr;
	HnswMorphCacheL1State l1_st;
	bool		used_l2 = false;

	if (unlikely(rec_bytes < sizeof(HnswMorphCacheRecHdr) || rec_bytes > HNSW_MORPHCACHE_MAX_REC_BYTES))
		return false;

	pg_read_barrier();
	tail_before = pg_atomic_read_u64(&ctrl->tail_off);
	if (unlikely(ring_off < tail_before))
		return false;

	phys = HnswMorphCachePhysOff(ring_off, ring_cap);
	if (unlikely(phys + rec_bytes > ring_cap))
		return false;

	/*
	 * Lazy L2 copy: copy ONLY 40B header + optional inline scalar + L1/sub-bit
	 * residual first (skipping both L2 and Adj lines).
	 */
	max_l1_bytes = (uint32) sizeof(HnswMorphCacheRecHdr) + 4U +
		(uint32) HNSW_SPECTRAL_MAX_TOP_BYTES +
		HnswMorphCacheTierResBytes((int) sq->dim, HnswMorphCacheMetaTier(meta));
	copy_bytes = Min(rec_bytes, max_l1_bytes);

	memcpy(local_buf, HnswMorphCacheGetRingBase() + phys, copy_bytes);

	pg_read_barrier();
	tail_after = pg_atomic_read_u64(&ctrl->tail_off);
	if (unlikely(ring_off < tail_after))
		return false;

	hdr = (const HnswMorphCacheRecHdr *) local_buf;
	fw = hdr->frame_word;
	if (unlikely(!HnswMorphCacheFrameIsRec(fw) ||
				 HnswMorphCacheFrameRecBytes(fw) != rec_bytes ||
				 HnswMorphCacheFrameIsL2(fw) != sq->is_l2 ||
				 hdr->dbOid != sq->dbOid ||
				 hdr->relNode != sq->relNode ||
				 hdr->blkno != blkno ||
				 hdr->offno != offno ||
				 hdr->dim != sq->dim))
		return false;

	ep8 = HnswMorphCacheNbMetaEpoch8(hdr->nb_meta);
	if (unlikely(ep8 == 0 && sq->sp_curr_epoch > 0))
		return false;

	cur_gen = HnswDistFilterReadBlkGen(sq->rel_hash, blkno);
	if (unlikely((cur_gen & UINT64CONST(0xFFFF)) != 0 ||
				 (uint16) (cur_gen >> 16) != hdr->elem_gen16))
		return false;

	sp_flags = HnswMorphCacheFrameSpFlags(fw);
	rec_tier = HnswMorphCacheFrameTier(fw);
	rec_pca_blocks = HnswMorphCacheFramePcaBlocks(fw);
	rec_block0_i8 = HnswMorphCacheFrameBlock0I8(fw);
	if (unlikely(!HnswSpectralResolveEpoch8(sq->dbOid, sq->relNode, sq->dim,
											sq->sp_curr_epoch, ep8, &basis_epoch)))
	{
		if ((sp_flags & (HNSW_SPECTRAL_FLAG_R_ACTIVE | HNSW_SPECTRAL_FLAG_USES_MU)) == 0 &&
			rec_pca_blocks == 0)
			basis_epoch = 0;
		else
			return false;
	}

	l1_sec_bytes = HnswMorphCacheL1SectionBytesFromFrame(fw, hdr->dim);
	if (unlikely((uint32) sizeof(HnswMorphCacheRecHdr) + l1_sec_bytes > copy_bytes))
		return false;

	extra_off = (uint32) sizeof(HnswMorphCacheRecHdr);
	if (sq->is_l2)
	{
		half_norm2_x = hdr->scalar0;
		/* Always stored inline for L2 so qp->q_uses_mu works even when x_uses_mu == false */
		memcpy(&dot_x_mu, local_buf + extra_off, sizeof(float));
		extra_off += sizeof(float);
	}
	else
	{
		half_norm2_x = 0.0f;
		dot_x_mu = hdr->scalar0;
	}
	norm2_res = HnswMorphCacheBf16ToFloat(hdr->norm2_res_bf16);

	l1_ptr = local_buf + extra_off;
	if (unlikely(!HnswSpectralEvalMorphCacheL1(sq,
										 basis_epoch,
										 sp_flags,
										 rec_tier,
										 rec_pca_blocks,
										 rec_block0_i8,
										 half_norm2_x,
										 hdr->scale_res,
										 dot_x_mu,
										 norm2_res,
										 l1_ptr,
										 &l1_st,
										 &out->dist_hat,
										 &out->sigma)))
		return false;

	/* Only read contiguous L2 plane when candidate is within 2-sigma of beam cutoff */
	if (rec_tier == HNSW_MORPHCACHE_TIER_L2 &&
		(!have_cutoff || (out->dist_hat - 2.0f * out->sigma <= cutoff_dist)))
	{
		uint32		l2_off = (uint32) sizeof(HnswMorphCacheRecHdr) + l1_sec_bytes;
		uint32		l2_tot = (uint32) sizeof(HnswMorphCacheL2Hdr) +
			HnswMorphCacheTierResBytes((int) sq->dim, HNSW_MORPHCACHE_TIER_L1);
		uint8		l2_local[sizeof(HnswMorphCacheL2Hdr) + HNSW_DIST_FILTER_BIT_BYTES + 64];

		if (likely(l2_off + l2_tot <= rec_bytes && l2_tot + 64U <= sizeof(l2_local)))
		{
			memcpy(l2_local, HnswMorphCacheGetRingBase() + phys + l2_off, l2_tot);
			pg_read_barrier();
			if (unlikely(ring_off < pg_atomic_read_u64(&ctrl->tail_off)))
				return false;

			HnswSpectralEvalMorphCacheL2(sq, &l1_st,
								   (const HnswMorphCacheL2Hdr *) l2_local,
								   l2_local + sizeof(HnswMorphCacheL2Hdr),
								   &out->dist_hat, &out->sigma);
			used_l2 = true;
		}
	}

	HnswMorphCacheMarkDirHit(dir_hit->set_idx, dir_hit->way, meta, false);

	out->neighborPage = hdr->neighborPage;
	out->neighborOffno = HnswMorphCacheNbMetaOffno(hdr->nb_meta);
	out->level = HnswMorphCacheNbMetaLevel(hdr->nb_meta);
	out->version = HnswMorphCacheNbMetaVersion(hdr->nb_meta);
	out->tier = rec_tier;
	out->has_adj = ((sp_flags & HNSW_MORPHCACHE_FLAG_HAS_ADJ) != 0);
	out->used_l2 = used_l2;
	out->stale_epoch = ((uint32) basis_epoch < sq->sp_curr_epoch);
	return true;
}

int
HnswMorphCacheLookupAdjOnPop(const HnswDistFilterQuery *sq,
					   BlockNumber blkno, OffsetNumber offno,
					   bool mark_hits,
					   uint64 *tids48_out, int *n_tids_out,
					   uint8 *code_copy_out, uint32 *code_copy_bytes_out,
					   HnswMorphCacheDirHit *dir_hit_out)
{
	HnswMorphCacheCtrl *ctrl = hnsw_morphcache_ctrl;
	uint64		tid48 = ((uint64) blkno << 16) | (uint64) offno;
	uint64		kh = HnswDistFilterKeyHashFromTid48(sq->rel_hash, tid48);
	HnswMorphCacheDirHit hit;
	uint64		meta;
	uint64		ring_off;
	uint32		rec_bytes;
	uint64		ring_cap = ctrl->ring_cap;
	uint64		tail_before;
	uint64		tail_after;
	uint64		phys;
	const uint8 *rec_ptr;
	uint8		local_buf[HNSW_MORPHCACHE_MAX_REC_BYTES + 8];
	const HnswMorphCacheRecHdr *hdr;
	uint32		fw;
	uint64		cur_elem_gen;
	uint32		code_bytes;

	*n_tids_out = 0;
	if (code_copy_bytes_out != NULL)
		*code_copy_bytes_out = 0;
	if (dir_hit_out != NULL)
		dir_hit_out->found = false;

	if (!HnswMorphCacheProbeDir(kh, &hit))
		return -1;

	meta = hit.meta;
	ring_off = HnswMorphCacheMetaOff(meta);
	rec_bytes = HnswMorphCacheMetaRecBytes(meta);
	if (unlikely(rec_bytes < sizeof(HnswMorphCacheRecHdr) || rec_bytes > HNSW_MORPHCACHE_MAX_REC_BYTES))
		return -1;

	pg_read_barrier();
	tail_before = pg_atomic_read_u64(&ctrl->tail_off);
	if (unlikely(ring_off < tail_before))
		return -1;

	phys = HnswMorphCachePhysOff(ring_off, ring_cap);
	if (unlikely(phys + rec_bytes > ring_cap))
		return -1;
	rec_ptr = HnswMorphCacheGetRingBase() + phys;

	/*
	 * Fast path: when meta has_adj, decode Elias-Fano directly in-place from
	 * the ring buffer (protected by 64KB quarantine + 4KB zero tail guard)
	 * and validate tail_off once after decode.
	 */
	if (likely(HnswMorphCacheMetaHasAdj(meta)))
	{
		HnswMorphCacheRecHdr hdr_local;
		uint32		hfw;
		uint8		adj_cnt;
		uint32		adj_off;
		uint32		adj_avail;
		uint64		cur_nb_gen;
		uint16		adj_nb_gen16 = 0;
		int			decoded;

		memcpy(&hdr_local, rec_ptr, sizeof(HnswMorphCacheRecHdr));
		hfw = hdr_local.frame_word;
		if (likely(HnswMorphCacheFrameIsRec(hfw) &&
				   HnswMorphCacheFrameRecBytes(hfw) == rec_bytes &&
				   HnswMorphCacheFrameIsL2(hfw) == sq->is_l2 &&
				   hdr_local.dbOid == sq->dbOid &&
				   hdr_local.relNode == sq->relNode &&
				   hdr_local.blkno == blkno &&
				   hdr_local.offno == offno &&
				   hdr_local.dim == sq->dim))
		{
			adj_cnt = HnswMorphCacheFrameAdjCount(hfw);
			if (likely(adj_cnt > 0))
			{
				code_bytes = (uint32) sizeof(HnswMorphCacheRecHdr) +
					HnswMorphCacheL1SectionBytesFromFrame(hfw, hdr_local.dim) +
					HnswMorphCacheL2SectionBytesFromFrame(hfw, hdr_local.dim);
				adj_off = code_bytes;
				adj_avail = (rec_bytes > adj_off) ? (rec_bytes - adj_off) : 0U;

				if (likely(adj_avail >= sizeof(HnswMorphCacheAdjHdr)))
				{
					decoded = HnswMorphCacheDecodeAdjEF(rec_ptr + adj_off, adj_avail,
												  (int) adj_cnt, tids48_out, &adj_nb_gen16);
					pg_read_barrier();
					tail_after = pg_atomic_read_u64(&ctrl->tail_off);
					if (unlikely(ring_off < tail_after))
						return -1;

					if (likely(decoded == (int) adj_cnt))
					{
						cur_nb_gen = HnswDistFilterReadBlkGen(sq->rel_hash, hdr_local.neighborPage);
						if (likely((cur_nb_gen & UINT64CONST(0xFFFF)) == 0 &&
								   adj_nb_gen16 == (uint16) (cur_nb_gen >> 16)))
						{
							if (mark_hits)
								HnswMorphCacheMarkDirHit(hit.set_idx, hit.way, meta, true);
							*n_tids_out = decoded;
							if (dir_hit_out != NULL)
								*dir_hit_out = hit;
							return 1;
						}
					}
				}
			}
		}
		else
		{
			pg_read_barrier();
			if (unlikely(ring_off < pg_atomic_read_u64(&ctrl->tail_off)))
				return -1;
			return -1;
		}
	}

	/*
	 * Adj missing or stale nb_gen: copy [Hdr | Extra | L1 (| L2)] so caller can
	 * upgrade to [Code | Adj] right after reading neighborPage without vector I/O.
	 */
	memcpy(local_buf, rec_ptr, rec_bytes);
	pg_read_barrier();
	tail_after = pg_atomic_read_u64(&ctrl->tail_off);
	if (unlikely(ring_off < tail_after))
		return -1;

	hdr = (const HnswMorphCacheRecHdr *) local_buf;
	fw = hdr->frame_word;
	if (unlikely(!HnswMorphCacheFrameIsRec(fw) ||
				 HnswMorphCacheFrameRecBytes(fw) != rec_bytes ||
				 HnswMorphCacheFrameIsL2(fw) != sq->is_l2 ||
				 hdr->dbOid != sq->dbOid ||
				 hdr->relNode != sq->relNode ||
				 hdr->blkno != blkno ||
				 hdr->offno != offno ||
				 hdr->dim != sq->dim))
		return -1;

	cur_elem_gen = HnswDistFilterReadBlkGen(sq->rel_hash, blkno);
	if (unlikely((cur_elem_gen & UINT64CONST(0xFFFF)) != 0 ||
				 (uint16) (cur_elem_gen >> 16) != hdr->elem_gen16))
		return -1;

	if (mark_hits)
		HnswMorphCacheMarkDirHit(hit.set_idx, hit.way, meta, true);

	code_bytes = (uint32) sizeof(HnswMorphCacheRecHdr) +
		HnswMorphCacheL1SectionBytesFromFrame(fw, hdr->dim) +
		HnswMorphCacheL2SectionBytesFromFrame(fw, hdr->dim);
	if (likely(code_bytes <= rec_bytes && code_copy_out != NULL && code_copy_bytes_out != NULL))
	{
		memcpy(code_copy_out, local_buf, code_bytes);
		*code_copy_bytes_out = code_bytes;
	}
	if (dir_hit_out != NULL)
		*dir_hit_out = hit;
	return 0;
}

/* ============================================================================
 * MorphCache Allocator + Tail-Sweep CLOCK Rescue + 2-Choice HashDir Update
 * (All helpers below assume ctrl->ring_lock is held)
 * ============================================================================ */

static void
HnswMorphCacheDirUpsertLocked(uint64 kh, uint64 new_meta, uint32 *evicted_out)
{
	HnswMorphCacheCtrl *ctrl = hnsw_morphcache_ctrl;
	HnswMorphCacheDirSet *dir = HnswMorphCacheGetDirBase();
	uint32		nsets = ctrl->dir_sets;
	uint64		tag = kh | UINT64CONST(1);
	uint32		s1 = HnswMorphCacheDirSetIdx((uint32) kh, nsets);
	uint32		s2 = HnswMorphCacheDirSetIdx((uint32) (kh >> 32), nsets);
	uint64		tail_off = pg_atomic_read_u64(&ctrl->tail_off);
	int			empty1 = -1;
	int			empty2 = -1;
	int			free1 = 0;
	int			free2 = 0;
	int			victim1 = 0;
	int			victim2 = 0;
	uint64		min_off1 = UINT64_MAX;
	uint64		min_off2 = UINT64_MAX;
	uint32		target_s;
	int			target_w;

	for (int w = 0; w < HNSW_MORPHCACHE_DIR_WAYS; w++)
	{
		uint64		t = dir[s1].tags[w];

		if (t == tag)
		{
			pg_atomic_write_u64(&dir[s1].meta[w], new_meta);
			return;
		}
		if (t == 0)
		{
			if (empty1 < 0)
				empty1 = w;
			free1++;
		}
		else
		{
			uint64		m = pg_atomic_read_u64(&dir[s1].meta[w]);
			uint64		off = HnswMorphCacheMetaOff(m);

			if (off < tail_off)
			{
				if (empty1 < 0)
					empty1 = w;
				free1++;
			}
			else if (off < min_off1)
			{
				min_off1 = off;
				victim1 = w;
			}
		}
	}

	if (s2 != s1)
	{
		for (int w = 0; w < HNSW_MORPHCACHE_DIR_WAYS; w++)
		{
			uint64		t = dir[s2].tags[w];

			if (t == tag)
			{
				pg_atomic_write_u64(&dir[s2].meta[w], new_meta);
				return;
			}
			if (t == 0)
			{
				if (empty2 < 0)
					empty2 = w;
				free2++;
			}
			else
			{
				uint64		m = pg_atomic_read_u64(&dir[s2].meta[w]);
				uint64		off = HnswMorphCacheMetaOff(m);

				if (off < tail_off)
				{
					if (empty2 < 0)
						empty2 = w;
					free2++;
				}
				else if (off < min_off2)
				{
					min_off2 = off;
					victim2 = w;
				}
			}
		}
	}

	/* Power-of-Two-Choices placement: pick the set with more free slots */
	if (free1 > 0 || free2 > 0)
	{
		if (free1 >= free2)
		{
			target_s = s1;
			target_w = empty1;
		}
		else
		{
			target_s = s2;
			target_w = empty2;
		}
	}
	else
	{
		/* Rare full-set conflict: evict oldest ring_off across both sets */
		if (s2 != s1 && min_off2 < min_off1)
		{
			target_s = s2;
			target_w = victim2;
		}
		else
		{
			target_s = s1;
			target_w = victim1;
		}
		if (evicted_out != NULL)
			(*evicted_out)++;
	}

	/* Clear old tag first if overwriting a live entry so readers never pair new meta + old tag */
	if (dir[target_s].tags[target_w] != 0)
	{
		__atomic_store_n(&dir[target_s].tags[target_w], UINT64CONST(0), __ATOMIC_RELEASE);
		pg_write_barrier();
	}
	pg_atomic_write_u64(&dir[target_s].meta[target_w], new_meta);
	pg_write_barrier();
	__atomic_store_n(&dir[target_s].tags[target_w], tag, __ATOMIC_RELEASE);
}

static bool
HnswMorphCacheDirFindAtOffLocked(uint64 kh, uint64 expected_off,
						   uint32 *set_out, int *way_out, uint64 *meta_out)
{
	HnswMorphCacheCtrl *ctrl = hnsw_morphcache_ctrl;
	HnswMorphCacheDirSet *dir = HnswMorphCacheGetDirBase();
	uint32		nsets = ctrl->dir_sets;
	uint64		tag = kh | UINT64CONST(1);
	uint32		s1 = HnswMorphCacheDirSetIdx((uint32) kh, nsets);
	uint32		s2 = HnswMorphCacheDirSetIdx((uint32) (kh >> 32), nsets);

	for (int w = 0; w < HNSW_MORPHCACHE_DIR_WAYS; w++)
	{
		if (dir[s1].tags[w] == tag)
		{
			uint64		m = pg_atomic_read_u64(&dir[s1].meta[w]);

			if (HnswMorphCacheMetaOff(m) == expected_off)
			{
				*set_out = s1;
				*way_out = w;
				*meta_out = m;
				return true;
			}
		}
	}
	if (s2 != s1)
	{
		for (int w = 0; w < HNSW_MORPHCACHE_DIR_WAYS; w++)
		{
			if (dir[s2].tags[w] == tag)
			{
				uint64		m = pg_atomic_read_u64(&dir[s2].meta[w]);

				if (HnswMorphCacheMetaOff(m) == expected_off)
				{
					*set_out = s2;
					*way_out = w;
					*meta_out = m;
					return true;
				}
			}
		}
	}
	return false;
}

#define HNSW_MORPHCACHE_MAX_RESCUES		32
#define HNSW_MORPHCACHE_RESCUE_BUF_CAP	16384U

typedef struct HnswMorphCacheRescueItem
{
	uint64		kh;
	uint32		buf_off;
	uint32		rec_bytes;
	bool		has_adj;
	bool		popped;
	uint8		next_hits;
	uint8		tier;
}			HnswMorphCacheRescueItem;

/*
 * Write a contiguous record into the MorphCache at *head_inout, inserting a
 * pad sentinel if the end-of-ring sliver is too small. Caller guarantees
 * tail_off has already advanced past all overwritten bytes + pg_memory_barrier.
 */
static inline uint64
HnswMorphCachePlaceRecordLocked(uint8 *ring_base, uint64 ring_cap,
						  uint64 *head_inout, const uint8 *src, uint32 rec_bytes)
{
	uint64		head = *head_inout;
	uint64		phys = HnswMorphCachePhysOff(head, ring_cap);
	uint64		rec_off;

	if (phys + (uint64) rec_bytes > ring_cap)
	{
		uint32		sliver = (uint32) (ring_cap - phys);

		/*
		 * If sliver >= 4B, write an exact-length pad sentinel so the CLOCK sweep
		 * skips straight to 0. If sliver is 1..3B, both placer and sweeper wrap
		 * implicitly without writing past ring_cap into the 4KB zero guard tail.
		 */
		if (sliver >= (uint32) sizeof(uint32))
		{
			uint32		pad_word = HnswMorphCachePackPadWord(sliver);

			memcpy(ring_base + phys, &pad_word, sizeof(uint32));
		}
		head += sliver;
		phys = 0;
	}

	rec_off = head;
	memcpy(ring_base + phys, src, rec_bytes);
	*head_inout = head + (uint64) rec_bytes;
	return rec_off;
}

/*
 * Append a fully built local record to the MorphCache, performing bounded
 * tail-sweep 1-rung-per-wrap CLOCK rescue and zero-I/O in-RAM demotion
 * (L2->L1->Q50->Q25 and cold Adj shedding) when ring space must be reclaimed.
 */
static bool
HnswMorphCacheAppendRecord(uint64 kh, const uint8 *rec_buf, uint32 rec_bytes,
					 bool has_adj, uint8 tier, bool mark_popped,
					 bool skip_if_richer)
{
	HnswMorphCacheCtrl *ctrl = hnsw_morphcache_ctrl;
	uint8	   *ring_base = HnswMorphCacheGetRingBase();
	uint64		ring_cap = ctrl->ring_cap;
	uint64		guard = ctrl->guard_bytes;
	uint64		usable_cap;
	HnswMorphCacheRescueItem rescues[HNSW_MORPHCACHE_MAX_RESCUES];
	uint8		rescue_buf[HNSW_MORPHCACHE_RESCUE_BUF_CAP];
	int			n_rescues = 0;
	uint32		rescue_bytes_sum = 0;
	uint32		max_rescue_bytes;
	uint32		local_rescues = 0;
	uint32		local_rescue_bytes = 0;
	uint32		local_demotions = 0;
	uint32		local_dir_evictions = 0;
	bool		appended = false;
	const HnswMorphCacheRecHdr *new_hdr = (const HnswMorphCacheRecHdr *) rec_buf;

	Assert(rec_bytes >= sizeof(HnswMorphCacheRecHdr) && rec_bytes <= HNSW_MORPHCACHE_MAX_REC_BYTES);
	if (unlikely(ring_cap <= guard + HNSW_MORPHCACHE_MAX_REC_BYTES * 4))
		return false;
	usable_cap = ring_cap - guard;
	max_rescue_bytes = (uint32) Min((uint64) HNSW_MORPHCACHE_RESCUE_BUF_CAP, usable_cap >> 3);

	SpinLockAcquire(&ctrl->ring_lock);
	{
		uint64		head = pg_atomic_read_u64(&ctrl->head_off);
		uint64		tail = pg_atomic_read_u64(&ctrl->tail_off);
		uint64		sweep = ctrl->sweep_off;
		uint32		ewma_q16 = pg_atomic_read_u32(&ctrl->ewma_code_hit_q16);
		uint8		ctrl_target = (uint8) pg_atomic_read_u32(&ctrl->target_tier);
		bool		ring_wrapped = (pg_atomic_read_u32(&ctrl->ring_wrapped) != 0);
		bool		code_pressure = (ewma_q16 > 0U && ewma_q16 < 64225U);	/* < 98% CodeHit */
		uint64		need_worst;
		uint64		req_tail;

		/* Deduplicate concurrent identical/less-rich inserts before allocating */
		if (skip_if_richer)
		{
			HnswMorphCacheDirSet *dir = HnswMorphCacheGetDirBase();
			uint32		nsets = ctrl->dir_sets;
			uint64		tag = kh | UINT64CONST(1);
			uint32		s1 = HnswMorphCacheDirSetIdx((uint32) kh, nsets);
			uint32		s2 = HnswMorphCacheDirSetIdx((uint32) (kh >> 32), nsets);
			uint64		ex_meta = 0;

			for (int w = 0; w < HNSW_MORPHCACHE_DIR_WAYS; w++)
				if (dir[s1].tags[w] == tag)
				{
					ex_meta = pg_atomic_read_u64(&dir[s1].meta[w]);
					break;
				}
			if (ex_meta == 0 && s2 != s1)
			{
				for (int w = 0; w < HNSW_MORPHCACHE_DIR_WAYS; w++)
					if (dir[s2].tags[w] == tag)
					{
						ex_meta = pg_atomic_read_u64(&dir[s2].meta[w]);
						break;
					}
			}

			if (ex_meta != 0 && HnswMorphCacheMetaOff(ex_meta) >= tail)
			{
				uint64		ex_phys = HnswMorphCachePhysOff(HnswMorphCacheMetaOff(ex_meta), ring_cap);
				uint32		ex_len = HnswMorphCacheMetaRecBytes(ex_meta);

				if (ex_len >= sizeof(HnswMorphCacheRecHdr) && ex_phys + ex_len <= ring_cap)
				{
					HnswMorphCacheRecHdr eh_val;
					uint32		efw;
					uint8		ex_ep8;
					uint8		new_ep8;

					memcpy(&eh_val, ring_base + ex_phys, sizeof(HnswMorphCacheRecHdr));
					efw = eh_val.frame_word;
					ex_ep8 = HnswMorphCacheNbMetaEpoch8(eh_val.nb_meta);
					new_ep8 = HnswMorphCacheNbMetaEpoch8(new_hdr->nb_meta);

					if (HnswMorphCacheFrameIsRec(efw) &&
						eh_val.dbOid == new_hdr->dbOid &&
						eh_val.relNode == new_hdr->relNode &&
						eh_val.blkno == new_hdr->blkno &&
						eh_val.offno == new_hdr->offno &&
						eh_val.dim == new_hdr->dim &&
						eh_val.elem_gen16 == new_hdr->elem_gen16 &&
						(ex_ep8 == new_ep8 || (ex_ep8 != 0 && new_ep8 == 0)))
					{
						uint8		ex_tier = HnswMorphCacheMetaTier(ex_meta);
						bool		ex_has_adj = HnswMorphCacheMetaHasAdj(ex_meta);

						if (ex_has_adj && has_adj)
						{
							uint32		ex_adj_off = (uint32) sizeof(HnswMorphCacheRecHdr) +
								HnswMorphCacheL1SectionBytesFromFrame(efw, eh_val.dim) +
								HnswMorphCacheL2SectionBytesFromFrame(efw, eh_val.dim);
							uint32		new_adj_off = (uint32) sizeof(HnswMorphCacheRecHdr) +
								HnswMorphCacheL1SectionBytesFromFrame(new_hdr->frame_word, new_hdr->dim) +
								HnswMorphCacheL2SectionBytesFromFrame(new_hdr->frame_word, new_hdr->dim);

							if (ex_adj_off + sizeof(HnswMorphCacheAdjHdr) <= ex_len &&
								new_adj_off + sizeof(HnswMorphCacheAdjHdr) <= rec_bytes)
							{
								HnswMorphCacheAdjHdr ex_ah;
								HnswMorphCacheAdjHdr new_ah;

								memcpy(&ex_ah, ring_base + ex_phys + ex_adj_off, sizeof(HnswMorphCacheAdjHdr));
								memcpy(&new_ah, rec_buf + new_adj_off, sizeof(HnswMorphCacheAdjHdr));
								if (ex_ah.nb_gen16 != new_ah.nb_gen16)
									ex_has_adj = false;
							}
							else
								ex_has_adj = false;
						}

						if (ex_tier >= tier && (ex_has_adj || !has_adj))
						{
							SpinLockRelease(&ctrl->ring_lock);
							return false;
						}
					}
				}
			}
		}

		/* Conservative space estimate including potential wrap sliver */
		need_worst = (uint64) rec_bytes + (uint64) HNSW_MORPHCACHE_MAX_REC_BYTES;
		req_tail = (head + need_worst > usable_cap) ? (head + need_worst - usable_cap) : 0;

		if (req_tail > tail)
		{
			if (!ring_wrapped)
			{
				pg_atomic_write_u32(&ctrl->ring_wrapped, 1);
				ring_wrapped = true;
			}

			while (sweep < req_tail && sweep < head)
			{
				uint64		sphys = HnswMorphCachePhysOff(sweep, ring_cap);
				uint32		s_fw;
				uint32		s_len;

				/* Implicit wrap past 1..3B end-of-ring sliver */
				if (unlikely(ring_cap - sphys < (uint64) sizeof(uint32)))
				{
					sweep += (ring_cap - sphys);
					continue;
				}

				memcpy(&s_fw, ring_base + sphys, sizeof(uint32));

				if (HnswMorphCacheFrameIsPad(s_fw))
				{
					s_len = HnswMorphCacheFramePadSliver(s_fw);
					if (unlikely(s_len == 0 || sphys + s_len > ring_cap))
					{
						sweep += (ring_cap - sphys);
						break;
					}
					sweep += s_len;
					continue;
				}

				s_len = HnswMorphCacheFrameRecBytes(s_fw);
				if (unlikely(!HnswMorphCacheFrameIsRec(s_fw) ||
							 s_len < sizeof(HnswMorphCacheRecHdr) ||
							 s_len > HNSW_MORPHCACHE_MAX_REC_BYTES ||
							 sphys + s_len > ring_cap))
				{
					sweep = req_tail;
					break;
				}

				{
					HnswMorphCacheRecHdr sh;
					uint64		s_rel_hash;
					uint64		s_tid48;
					uint64		s_kh;
					uint32		d_set;
					int			d_way;
					uint64		d_meta;

					memcpy(&sh, ring_base + sphys, sizeof(HnswMorphCacheRecHdr));
					s_rel_hash = HnswDistFilterRelHash(sh.dbOid, sh.relNode);
					s_tid48 = ((uint64) sh.blkno << 16) | (uint64) sh.offno;
					s_kh = HnswDistFilterKeyHashFromTid48(s_rel_hash, s_tid48);

					if (HnswMorphCacheDirFindAtOffLocked(s_kh, sweep, &d_set, &d_way, &d_meta))
					{
						uint8		hits = HnswMorphCacheMetaHits(d_meta);
						bool		popped = HnswMorphCacheMetaPopped(d_meta);
						uint8		s_adj_cnt = HnswMorphCacheFrameAdjCount(s_fw);
						uint8		s_tier = HnswMorphCacheFrameTier(s_fw);
						uint8		min_tier = HnswMorphCacheMinTier((int) sh.dim);
						uint8		target_clamped = HnswMorphCacheClampTier((int) sh.dim, ctrl_target);
						uint8		policy_floor = code_pressure ? min_tier : Max(target_clamped, min_tier);
						bool		can_shrink = (s_adj_cnt > 0) || (s_tier > min_tier);
						bool		should_rescue = (hits >= 1 || popped || can_shrink);
						bool		did_rescue = false;

						if (should_rescue && n_rescues < HNSW_MORPHCACHE_MAX_RESCUES && s_kh != kh)
						{
							uint8		s_flags = HnswMorphCacheFrameSpFlags(s_fw);
							uint8		s_pca_blocks = HnswMorphCacheFramePcaBlocks(s_fw);
							bool		s_block0_i8 = HnswMorphCacheFrameBlock0I8(s_fw);
							uint32		extra_top_len = HnswMorphCacheExtraScalarBytesFromFrame(s_fw, sh.dim) +
								HnswMorphCacheTopBytesFromFrame(s_fw, sh.dim);
							uint32		old_res_len = HnswMorphCacheTierResBytes((int) sh.dim, s_tier);
							uint32		l1_len = extra_top_len + old_res_len;
							uint32		l2_len = HnswMorphCacheL2SectionBytesFromFrame(s_fw, sh.dim);
							uint8		demote_floor = (s_adj_cnt > 0) ? policy_floor : min_tier;
							uint8		new_tier = s_tier;
							uint32		new_res_len;
							bool		demoted_tier = false;
							bool		keep_adj;
							uint32		adj_src_off = (uint32) sizeof(HnswMorphCacheRecHdr) + l1_len + l2_len;
							uint32		adj_src_len = (s_len > adj_src_off) ? (s_len - adj_src_off) : 0U;
							uint32		keep_l2_len;
							uint32		keep_adj_len;
							uint32		new_rec_bytes;

							/*
							 * Utility-ordered 1-rung-per-wrap CLOCK degradation:
							 *   1. Any record above policy_floor sheds 1 rung of excess
							 *      precision per wrap (preserving EF-Adj) so warm-up L1/L2
							 *      hubs compact cleanly to t_safe under memory pressure.
							 *   2. Cold (hits == 0) code-only leaves step down 1 rung per
							 *      wrap to min_tier before eviction (protecting CodeHit).
							 *   3. Cold (!popped) EF-Adj is shed once at policy_floor.
							 */
							if (s_tier > policy_floor)
							{
								new_tier = (uint8) (s_tier - 1U);
								if (new_tier < policy_floor)
									new_tier = policy_floor;
								demoted_tier = (new_tier < s_tier);
							}
							else if (hits == 0 && s_tier > demote_floor)
							{
								new_tier = (uint8) (s_tier - 1U);
								if (new_tier < demote_floor)
									new_tier = demote_floor;
								demoted_tier = (new_tier < s_tier);
							}

							keep_adj = (s_adj_cnt > 0) &&
								(adj_src_len >= sizeof(HnswMorphCacheAdjHdr)) &&
								(popped || demoted_tier);

							new_res_len = HnswMorphCacheTierResBytes((int) sh.dim, new_tier);
							keep_l2_len = (new_tier == HNSW_MORPHCACHE_TIER_L2 && l2_len > 0 &&
										   (uint32) sizeof(HnswMorphCacheRecHdr) + l1_len + l2_len <= s_len)
								? l2_len : 0U;
							keep_adj_len = keep_adj ? adj_src_len : 0U;
							new_rec_bytes = (uint32) sizeof(HnswMorphCacheRecHdr) +
								extra_top_len + new_res_len + keep_l2_len + keep_adj_len;

							if (new_rec_bytes <= HNSW_MORPHCACHE_MAX_REC_BYTES &&
								rescue_bytes_sum + new_rec_bytes <= max_rescue_bytes)
							{
								HnswMorphCacheRescueItem *ri = &rescues[n_rescues];
								uint8	   *dst = rescue_buf + rescue_bytes_sum;
								HnswMorphCacheRecHdr *rh = (HnswMorphCacheRecHdr *) dst;
								uint32		dst_off = (uint32) sizeof(HnswMorphCacheRecHdr);
								uint8		new_flags = s_flags;
								uint8		new_adj_cnt = keep_adj ? s_adj_cnt : 0U;

								memcpy(rh, &sh, sizeof(HnswMorphCacheRecHdr));
								if (extra_top_len > 0)
								{
									memcpy(dst + dst_off,
										   ring_base + sphys + sizeof(HnswMorphCacheRecHdr),
										   extra_top_len);
									dst_off += extra_top_len;
								}
								memcpy(dst + dst_off,
									   ring_base + sphys + sizeof(HnswMorphCacheRecHdr) + extra_top_len,
									   new_res_len);
								dst_off += new_res_len;

								if (new_res_len < old_res_len && new_res_len > 0)
								{
									/* Zero-byte isotropic scale adjustment for truncated prefix */
									rh->scale_res *= ((float) old_res_len / (float) new_res_len);
									local_demotions++;
								}

								if (keep_l2_len > 0)
								{
									memcpy(dst + dst_off,
										   ring_base + sphys + sizeof(HnswMorphCacheRecHdr) + l1_len,
										   keep_l2_len);
									dst_off += keep_l2_len;
								}
								else
								{
									if (s_tier == HNSW_MORPHCACHE_TIER_L2)
										local_demotions++;
									new_flags &= (uint8) ~HNSW_MORPHCACHE_FLAG_HAS_L2;
								}

								if (keep_adj_len > 0)
								{
									memcpy(dst + dst_off, ring_base + sphys + adj_src_off, keep_adj_len);
									dst_off += keep_adj_len;
									ri->has_adj = true;
								}
								else
								{
									if (s_adj_cnt > 0)
										local_demotions++;
									new_flags &= (uint8) ~HNSW_MORPHCACHE_FLAG_HAS_ADJ;
									ri->has_adj = false;
								}

								rh->frame_word = HnswMorphCachePackFrameWord(dst_off,
																	   new_adj_cnt,
																	   new_flags,
																	   new_tier,
																	   HnswMorphCacheFrameIsL2(s_fw),
																	   s_pca_blocks,
																	   s_block0_i8);
								ri->kh = s_kh;
								ri->buf_off = rescue_bytes_sum;
								ri->rec_bytes = dst_off;
								ri->tier = new_tier;
								/* Standard 1-bit CLOCK: clear popped on wrap, decay hits */
								ri->popped = false;
								ri->next_hits = (uint8) (hits >> 1);
								n_rescues++;
								rescue_bytes_sum += dst_off;
								local_rescues++;
								local_rescue_bytes += dst_off;
								did_rescue = true;

								need_worst = (uint64) rec_bytes + (uint64) rescue_bytes_sum +
									(uint64) HNSW_MORPHCACHE_MAX_REC_BYTES;
								req_tail = (head + need_worst > usable_cap)
									? (head + need_worst - usable_cap) : 0;
							}
						}

						if (!did_rescue)
						{
							HnswMorphCacheDirSet *dir = HnswMorphCacheGetDirBase();

							__atomic_store_n(&dir[d_set].tags[d_way], UINT64CONST(0), __ATOMIC_RELEASE);
							pg_write_barrier();
							pg_atomic_write_u64(&dir[d_set].meta[d_way], UINT64CONST(0));
						}
					}
				}

				sweep += s_len;
			}

			ctrl->sweep_off = sweep;
			pg_atomic_write_u64(&ctrl->tail_off, sweep);
			/* Full barrier: readers must observe new tail_off BEFORE any byte is overwritten */
			pg_memory_barrier();
		}

		{
			uint64		new_off = HnswMorphCachePlaceRecordLocked(ring_base, ring_cap,
															&head, rec_buf, rec_bytes);
			uint64		rescue_offs[HNSW_MORPHCACHE_MAX_RESCUES];

			for (int r = 0; r < n_rescues; r++)
				rescue_offs[r] = HnswMorphCachePlaceRecordLocked(ring_base, ring_cap,
														   &head, rescue_buf + rescues[r].buf_off,
														   rescues[r].rec_bytes);

			/* Release record payload bytes before publishing head_off and HashDir metas */
			pg_write_barrier();
			pg_atomic_write_u64(&ctrl->head_off, head);

			HnswMorphCacheDirUpsertLocked(kh,
									HnswMorphCachePackMeta(new_off, rec_bytes, has_adj, tier,
													 0, mark_popped),
									&local_dir_evictions);
			for (int r = 0; r < n_rescues; r++)
				HnswMorphCacheDirUpsertLocked(rescues[r].kh,
										HnswMorphCachePackMeta(rescue_offs[r], rescues[r].rec_bytes,
														 rescues[r].has_adj, rescues[r].tier,
														 rescues[r].next_hits, rescues[r].popped),
										&local_dir_evictions);
			appended = true;
		}
	}
	SpinLockRelease(&ctrl->ring_lock);

	hnsw_morphcache_stats.rescues += local_rescues;
	hnsw_morphcache_stats.rescue_bytes += local_rescue_bytes;
	hnsw_morphcache_stats.demotions += local_demotions;
	hnsw_morphcache_stats.dir_evictions += local_dir_evictions;
	return appended;
}

/* ============================================================================
 * Public Admission & In-Place Upgrade Paths (Lock-Free Encoding)
 * ============================================================================ */

void
HnswMorphCacheAdmitVector(const HnswDistFilterQuery *sq,
					BlockNumber blkno, OffsetNumber offno,
					uint8 level, uint8 version,
					BlockNumber neighborPage, OffsetNumber neighborOffno,
					const void *x_vec_raw,
					void *opt_entry, uint64 opt_ver, bool opt_validate,
					const uint64 *adj_tids48, int adj_count,
					uint32 nb_gen32, bool has_adj,
					uint8 target_tier, bool mark_popped,
					bool observe_reservoir)
{
	HnswMorphCacheCtrl *ctrl = hnsw_morphcache_ctrl;
	uint64		cur_gen;
	uint8		rec_buf[HNSW_MORPHCACHE_MAX_REC_BYTES + 16];
	HnswMorphCacheRecHdr *hdr = (HnswMorphCacheRecHdr *) rec_buf;
	uint8		l1_buf[HNSW_SPECTRAL_MAX_TOP_BYTES + HNSW_DIST_FILTER_BIT_BYTES];
	uint8		l2_plane[HNSW_DIST_FILTER_BIT_BYTES];
	HnswMorphCacheL2Hdr l2_hdr;
	int			l1_bytes = 0;
	int			l2_bytes = 0;
	float		half_norm2 = 0.0f;
	float		scale_res = 0.0f;
	float		dot_x_mu = 0.0f;
	float		norm2_res = 0.0f;
	uint16		basis_epoch = 0;
	uint8		sp_flags = 0;
	uint8		num_pca_blocks = 0;
	bool		block0_i8 = false;
	uint8		clamped_tier;
	uint8		actual_tier;
	uint32		off;
	uint64		tid48;
	uint64		kh;
	uint8		curr_ep8;
	bool		want_adj;
	bool		encoded_adj = false;

	if (unlikely(!sq->active || ctrl == NULL ||
				 ctrl->dir_sets == 0 ||
				 (opt_validate && opt_entry == NULL)))
		return;

	cur_gen = HnswDistFilterReadBlkGen(sq->rel_hash, blkno);
	if (unlikely((cur_gen & UINT64CONST(0xFFFF)) != 0))
		return;

	clamped_tier = HnswMorphCacheClampTier((int) sq->dim, target_tier);
	tid48 = ((uint64) blkno << 16) | (uint64) offno;
	kh = HnswDistFilterKeyHashFromTid48(sq->rel_hash, tid48);
	curr_ep8 = HnswMorphCachePackEpoch8(sq->sp_curr_epoch);
	want_adj = (has_adj && adj_tids48 != NULL && adj_count > 0 && adj_count <= HNSW_MAX_M * 2);

	/*
	 * Zero-re-encode fast path (Upgrade 3): if a valid current-epoch record
	 * already exists at >= clamped_tier, either skip redundant admission or
	 * reuse its cached code bytes verbatim when attaching fresh Adj.
	 */
	{
		HnswMorphCacheDirHit hit;

		if (HnswMorphCacheProbeDir(kh, &hit) && HnswMorphCacheMetaTier(hit.meta) >= clamped_tier)
		{
			uint64		ring_off = HnswMorphCacheMetaOff(hit.meta);
			uint32		ex_bytes = HnswMorphCacheMetaRecBytes(hit.meta);
			uint64		ring_cap = ctrl->ring_cap;
			uint64		phys = HnswMorphCachePhysOff(ring_off, ring_cap);

			if (ex_bytes >= sizeof(HnswMorphCacheRecHdr) && ex_bytes <= HNSW_MORPHCACHE_MAX_REC_BYTES &&
				ring_off >= pg_atomic_read_u64(&ctrl->tail_off) &&
				phys + ex_bytes <= ring_cap)
			{
				const uint8 *ex_ptr = HnswMorphCacheGetRingBase() + phys;
				HnswMorphCacheRecHdr oh;

				memcpy(&oh, ex_ptr, sizeof(HnswMorphCacheRecHdr));
				pg_read_barrier();
				if (ring_off >= pg_atomic_read_u64(&ctrl->tail_off))
				{
					uint32		ofw = oh.frame_word;

					if (HnswMorphCacheFrameIsRec(ofw) &&
						HnswMorphCacheFrameRecBytes(ofw) == ex_bytes &&
						HnswMorphCacheFrameIsL2(ofw) == sq->is_l2 &&
						oh.dbOid == sq->dbOid && oh.relNode == sq->relNode &&
						oh.blkno == blkno && oh.offno == offno &&
						oh.dim == sq->dim &&
						oh.elem_gen16 == (uint16) (cur_gen >> 16) &&
						HnswMorphCacheFrameTier(ofw) >= clamped_tier &&
						HnswMorphCacheNbMetaEpoch8(oh.nb_meta) == curr_ep8)
					{
						uint32		code_bytes = (uint32) sizeof(HnswMorphCacheRecHdr) +
							HnswMorphCacheL1SectionBytesFromFrame(ofw, oh.dim) +
							HnswMorphCacheL2SectionBytesFromFrame(ofw, oh.dim);

						if (!want_adj)
						{
							hnsw_morphcache_stats.zero_reencode_reuses++;
							return;
						}

						/* If existing record already has fresh matching Adj, nothing to do */
						if (HnswMorphCacheFrameAdjCount(ofw) > 0 &&
							code_bytes + sizeof(HnswMorphCacheAdjHdr) <= ex_bytes)
						{
							HnswMorphCacheAdjHdr ex_ah;

							memcpy(&ex_ah, ex_ptr + code_bytes, sizeof(HnswMorphCacheAdjHdr));
							pg_read_barrier();
							if (ring_off >= pg_atomic_read_u64(&ctrl->tail_off) &&
								ex_ah.nb_gen16 == (uint16) nb_gen32)
							{
								hnsw_morphcache_stats.zero_reencode_reuses++;
								return;
							}
						}

						/* Reuse cached code bytes directly without re-encoding PCA/FWHT! */
						if (code_bytes >= sizeof(HnswMorphCacheRecHdr) && code_bytes < HNSW_MORPHCACHE_MAX_REC_BYTES &&
							code_bytes <= ex_bytes)
						{
							memcpy(rec_buf, ex_ptr, code_bytes);
							pg_read_barrier();
							if (ring_off >= pg_atomic_read_u64(&ctrl->tail_off))
							{
								uint32		ef_bytes = HnswMorphCacheEncodeAdjEF(adj_tids48, adj_count,
																		   (uint16) nb_gen32,
																		   rec_buf + code_bytes,
																		   (HNSW_MORPHCACHE_MAX_REC_BYTES + 8U) - code_bytes);

								if (ef_bytes > 0 && code_bytes + ef_bytes <= HNSW_MORPHCACHE_MAX_REC_BYTES)
								{
									uint8		ex_tier = HnswMorphCacheFrameTier(ofw);
									uint8		ex_flags = (uint8) (HnswMorphCacheFrameSpFlags(ofw) | HNSW_MORPHCACHE_FLAG_HAS_ADJ);
									uint32		new_len = code_bytes + ef_bytes;

									HnswMorphCacheObserveAdjBytes(ef_bytes);
									hdr->frame_word = HnswMorphCachePackFrameWord(new_len,
																			(uint8) adj_count,
																			ex_flags,
																			ex_tier,
																			sq->is_l2,
																			HnswMorphCacheFramePcaBlocks(ofw),
																			HnswMorphCacheFrameBlock0I8(ofw));
									hnsw_morphcache_stats.zero_reencode_reuses++;
									(void) HnswMorphCacheAppendRecord(kh, rec_buf, new_len,
																true, ex_tier, mark_popped, true);
									return;
								}
							}
						}
					}
				}
			}
		}
	}

	if (!HnswSpectralEncodeMorphCacheL1L2(sq, x_vec_raw,
									opt_entry, opt_ver, opt_validate,
									blkno, cur_gen,
									clamped_tier, observe_reservoir,
									&half_norm2, &scale_res,
									&dot_x_mu, &norm2_res,
									&basis_epoch, &sp_flags,
									&num_pca_blocks, &block0_i8,
									l1_buf, &l1_bytes,
									&l2_hdr, l2_plane, &l2_bytes))
		return;

	{
		uint8		rec_adj_cnt = 0;

		actual_tier = clamped_tier;
		memset(hdr, 0, sizeof(HnswMorphCacheRecHdr));
		hdr->dbOid = sq->dbOid;
		hdr->relNode = sq->relNode;
		hdr->blkno = blkno;
		hdr->neighborPage = neighborPage;
		hdr->offno = offno;
		hdr->dim = sq->dim;
		hdr->nb_meta = HnswMorphCachePackNbMeta(neighborOffno, level, version,
										  HnswMorphCachePackEpoch8((uint32) basis_epoch));
		hdr->elem_gen16 = (uint16) (cur_gen >> 16);
		hdr->norm2_res_bf16 = HnswMorphCacheFloatToBf16(norm2_res);
		hdr->scale_res = scale_res;
		hdr->scalar0 = sq->is_l2 ? half_norm2 : dot_x_mu;

		off = (uint32) sizeof(HnswMorphCacheRecHdr);
		if (sq->is_l2)
		{
			memcpy(rec_buf + off, &dot_x_mu, sizeof(float));
			off += sizeof(float);
		}

		if (unlikely(off + (uint32) l1_bytes > HNSW_MORPHCACHE_MAX_REC_BYTES))
			return;
		memcpy(rec_buf + off, l1_buf, (Size) l1_bytes);
		off += (uint32) l1_bytes;

		if (actual_tier == HNSW_MORPHCACHE_TIER_L2)
		{
			if (l2_bytes > 0 &&
				off + (uint32) sizeof(HnswMorphCacheL2Hdr) + (uint32) l2_bytes <= HNSW_MORPHCACHE_MAX_REC_BYTES)
			{
				memcpy(rec_buf + off, &l2_hdr, sizeof(HnswMorphCacheL2Hdr));
				off += (uint32) sizeof(HnswMorphCacheL2Hdr);
				memcpy(rec_buf + off, l2_plane, (Size) l2_bytes);
				off += (uint32) l2_bytes;
				sp_flags |= HNSW_MORPHCACHE_FLAG_HAS_L2;
			}
			else
				actual_tier = HNSW_MORPHCACHE_TIER_L1;
		}

		if (want_adj)
		{
			uint32		ef_bytes = HnswMorphCacheEncodeAdjEF(adj_tids48, adj_count,
													   (uint16) nb_gen32,
													   rec_buf + off,
													   (HNSW_MORPHCACHE_MAX_REC_BYTES + 8U) - off);

			if (ef_bytes > 0 && off + ef_bytes <= HNSW_MORPHCACHE_MAX_REC_BYTES)
			{
				HnswMorphCacheObserveAdjBytes(ef_bytes);
				off += ef_bytes;
				rec_adj_cnt = (uint8) adj_count;
				sp_flags |= HNSW_MORPHCACHE_FLAG_HAS_ADJ;
				encoded_adj = true;
			}
		}

		if (unlikely(off > HNSW_MORPHCACHE_MAX_REC_BYTES))
			return;
		hdr->frame_word = HnswMorphCachePackFrameWord(off, rec_adj_cnt, sp_flags,
												actual_tier, sq->is_l2,
												num_pca_blocks, block0_i8);
	}

	(void) HnswMorphCacheAppendRecord(kh, rec_buf, off,
								encoded_adj, actual_tier,
								mark_popped, true);
}

void
HnswMorphCacheUpgradeAdjFromCopy(const HnswDistFilterQuery *sq,
						   const uint8 *code_copy, uint32 code_copy_bytes,
						   const uint64 *adj_tids48, int adj_count,
						   uint32 nb_gen32)
{
	uint8		rec_buf[HNSW_MORPHCACHE_MAX_REC_BYTES + 16];
	HnswMorphCacheRecHdr *hdr = (HnswMorphCacheRecHdr *) rec_buf;
	uint32		old_fw;
	uint8		sp_flags;
	uint32		ef_bytes;
	uint32		off;
	uint64		tid48;
	uint64		kh;
	uint8		tier;

	if (unlikely(!sq->active || code_copy == NULL ||
				 code_copy_bytes < sizeof(HnswMorphCacheRecHdr) ||
				 code_copy_bytes >= HNSW_MORPHCACHE_MAX_REC_BYTES ||
				 adj_tids48 == NULL || adj_count <= 0 || adj_count > HNSW_MAX_M * 2))
		return;

	memcpy(rec_buf, code_copy, code_copy_bytes);
	off = code_copy_bytes;
	ef_bytes = HnswMorphCacheEncodeAdjEF(adj_tids48, adj_count, (uint16) nb_gen32,
								   rec_buf + off,
								   (HNSW_MORPHCACHE_MAX_REC_BYTES + 8U) - off);
	if (unlikely(ef_bytes == 0 || off + ef_bytes > HNSW_MORPHCACHE_MAX_REC_BYTES))
		return;

	HnswMorphCacheObserveAdjBytes(ef_bytes);
	off += ef_bytes;

	old_fw = hdr->frame_word;
	tier = HnswMorphCacheFrameTier(old_fw);
	sp_flags = (uint8) (HnswMorphCacheFrameSpFlags(old_fw) | HNSW_MORPHCACHE_FLAG_HAS_ADJ);
	hdr->frame_word = HnswMorphCachePackFrameWord(off,
											(uint8) adj_count,
											sp_flags,
											tier,
											HnswMorphCacheFrameIsL2(old_fw),
											HnswMorphCacheFramePcaBlocks(old_fw),
											HnswMorphCacheFrameBlock0I8(old_fw));

	tid48 = ((uint64) hdr->blkno << 16) | (uint64) hdr->offno;
	kh = HnswDistFilterKeyHashFromTid48(sq->rel_hash, tid48);
	hnsw_morphcache_stats.zero_reencode_reuses++;
	(void) HnswMorphCacheAppendRecord(kh, rec_buf, off, true, tier, true, true);
}

void
HnswMorphCacheUpgradeTier(const HnswDistFilterQuery *sq,
					BlockNumber blkno, OffsetNumber offno,
					uint8 level, uint8 version,
					BlockNumber neighborPage, OffsetNumber neighborOffno,
					const void *x_vec_raw,
					void *opt_entry, uint64 opt_ver, bool opt_validate,
					uint8 target_tier)
{
	HnswMorphCacheCtrl *ctrl = hnsw_morphcache_ctrl;
	uint64		tid48 = ((uint64) blkno << 16) | (uint64) offno;
	uint64		kh = HnswDistFilterKeyHashFromTid48(sq->rel_hash, tid48);
	HnswMorphCacheDirHit hit;
	uint8		preserved_adj[1024];
	uint32		preserved_adj_len = 0;
	uint8		preserved_adj_cnt = 0;
	uint64		cur_gen;
	uint8		rec_buf[HNSW_MORPHCACHE_MAX_REC_BYTES + 16];
	HnswMorphCacheRecHdr *hdr = (HnswMorphCacheRecHdr *) rec_buf;
	uint8		l1_buf[HNSW_SPECTRAL_MAX_TOP_BYTES + HNSW_DIST_FILTER_BIT_BYTES];
	uint8		l2_plane[HNSW_DIST_FILTER_BIT_BYTES];
	HnswMorphCacheL2Hdr l2_hdr;
	int			l1_bytes = 0;
	int			l2_bytes = 0;
	float		half_norm2 = 0.0f;
	float		scale_res = 0.0f;
	float		dot_x_mu = 0.0f;
	float		norm2_res = 0.0f;
	uint16		basis_epoch = 0;
	uint8		sp_flags = 0;
	uint8		num_pca_blocks = 0;
	bool		block0_i8 = false;
	uint8		clamped_tier;
	uint8		actual_tier;
	uint32		off;
	uint8		curr_ep8 = HnswMorphCachePackEpoch8(sq->sp_curr_epoch);

	if (unlikely(!sq->active || ctrl == NULL || ctrl->dir_sets == 0))
		return;

	clamped_tier = HnswMorphCacheClampTier((int) sq->dim, target_tier);

	/*
	 * Check existing ring record: skip if already >= target_tier and current
	 * epoch, otherwise preserve valid compressed Adj across the promotion.
	 */
	if (HnswMorphCacheProbeDir(kh, &hit))
	{
		uint64		meta = hit.meta;
		uint64		ring_off = HnswMorphCacheMetaOff(meta);
		uint32		rec_bytes = HnswMorphCacheMetaRecBytes(meta);
		uint64		ring_cap = ctrl->ring_cap;
		uint64		phys = HnswMorphCachePhysOff(ring_off, ring_cap);

		if (rec_bytes >= sizeof(HnswMorphCacheRecHdr) && rec_bytes <= HNSW_MORPHCACHE_MAX_REC_BYTES &&
			ring_off >= pg_atomic_read_u64(&ctrl->tail_off) &&
			phys + rec_bytes <= ring_cap)
		{
			/* Fast skip when already >= clamped_tier at current epoch without copying full payload */
			if (HnswMorphCacheMetaTier(meta) >= clamped_tier)
			{
				HnswMorphCacheRecHdr hdr_chk;

				memcpy(&hdr_chk, HnswMorphCacheGetRingBase() + phys, sizeof(HnswMorphCacheRecHdr));
				pg_read_barrier();
				if (ring_off >= pg_atomic_read_u64(&ctrl->tail_off) &&
					HnswMorphCacheFrameIsRec(hdr_chk.frame_word) &&
					HnswMorphCacheFrameIsL2(hdr_chk.frame_word) == sq->is_l2 &&
					hdr_chk.dbOid == sq->dbOid && hdr_chk.relNode == sq->relNode &&
					hdr_chk.blkno == blkno && hdr_chk.offno == offno &&
					hdr_chk.dim == sq->dim &&
					HnswMorphCacheFrameTier(hdr_chk.frame_word) >= clamped_tier &&
					HnswMorphCacheNbMetaEpoch8(hdr_chk.nb_meta) == curr_ep8)
					return;
			}
			{
				uint8		old_buf[HNSW_MORPHCACHE_MAX_REC_BYTES];

				memcpy(old_buf, HnswMorphCacheGetRingBase() + phys, rec_bytes);
				pg_read_barrier();
				if (ring_off >= pg_atomic_read_u64(&ctrl->tail_off))
				{
					const HnswMorphCacheRecHdr *oh = (const HnswMorphCacheRecHdr *) old_buf;
					uint32		ofw = oh->frame_word;

					if (HnswMorphCacheFrameIsRec(ofw) &&
						HnswMorphCacheFrameIsL2(ofw) == sq->is_l2 &&
						oh->dbOid == sq->dbOid && oh->relNode == sq->relNode &&
						oh->blkno == blkno && oh->offno == offno && oh->dim == sq->dim)
					{
						uint8		o_adj_cnt = HnswMorphCacheFrameAdjCount(ofw);

						if (HnswMorphCacheFrameTier(ofw) >= clamped_tier &&
							HnswMorphCacheNbMetaEpoch8(oh->nb_meta) == curr_ep8)
							return;

						if (o_adj_cnt > 0)
						{
							uint32		adj_off = (uint32) sizeof(HnswMorphCacheRecHdr) +
								HnswMorphCacheL1SectionBytesFromFrame(ofw, oh->dim) +
								HnswMorphCacheL2SectionBytesFromFrame(ofw, oh->dim);
							uint32		adj_len = (rec_bytes > adj_off) ? (rec_bytes - adj_off) : 0U;
							uint64		cur_nb_gen = HnswDistFilterReadBlkGen(sq->rel_hash, oh->neighborPage);

							if (adj_len >= sizeof(HnswMorphCacheAdjHdr) && adj_len <= sizeof(preserved_adj) &&
								(cur_nb_gen & UINT64CONST(0xFFFF)) == 0)
							{
								HnswMorphCacheAdjHdr o_ah;

								memcpy(&o_ah, old_buf + adj_off, sizeof(HnswMorphCacheAdjHdr));
								if (o_ah.nb_gen16 == (uint16) (cur_nb_gen >> 16))
								{
									memcpy(preserved_adj, old_buf + adj_off, adj_len);
									preserved_adj_len = adj_len;
									preserved_adj_cnt = o_adj_cnt;
								}
							}
						}
					}
				}
			}
		}
	}

	cur_gen = HnswDistFilterReadBlkGen(sq->rel_hash, blkno);
	if (unlikely((cur_gen & UINT64CONST(0xFFFF)) != 0))
		return;

	if (!HnswSpectralEncodeMorphCacheL1L2(sq, x_vec_raw,
									opt_entry, opt_ver, opt_validate,
									blkno, cur_gen,
									clamped_tier, false,
									&half_norm2, &scale_res,
									&dot_x_mu, &norm2_res,
									&basis_epoch, &sp_flags,
									&num_pca_blocks, &block0_i8,
									l1_buf, &l1_bytes,
									&l2_hdr, l2_plane, &l2_bytes))
		return;

	actual_tier = clamped_tier;
	if (actual_tier == HNSW_MORPHCACHE_TIER_L2 && l2_bytes <= 0)
		actual_tier = HNSW_MORPHCACHE_TIER_L1;

	{
		uint8		rec_adj_cnt = 0;

		memset(hdr, 0, sizeof(HnswMorphCacheRecHdr));
		hdr->dbOid = sq->dbOid;
		hdr->relNode = sq->relNode;
		hdr->blkno = blkno;
		hdr->neighborPage = neighborPage;
		hdr->offno = offno;
		hdr->dim = sq->dim;
		hdr->nb_meta = HnswMorphCachePackNbMeta(neighborOffno, level, version,
										  HnswMorphCachePackEpoch8((uint32) basis_epoch));
		hdr->elem_gen16 = (uint16) (cur_gen >> 16);
		hdr->norm2_res_bf16 = HnswMorphCacheFloatToBf16(norm2_res);
		hdr->scale_res = scale_res;
		hdr->scalar0 = sq->is_l2 ? half_norm2 : dot_x_mu;

		off = (uint32) sizeof(HnswMorphCacheRecHdr);
		if (sq->is_l2)
		{
			memcpy(rec_buf + off, &dot_x_mu, sizeof(float));
			off += sizeof(float);
		}

		if (unlikely(off + (uint32) l1_bytes > HNSW_MORPHCACHE_MAX_REC_BYTES))
			return;
		memcpy(rec_buf + off, l1_buf, (Size) l1_bytes);
		off += (uint32) l1_bytes;

		if (actual_tier == HNSW_MORPHCACHE_TIER_L2)
		{
			if (off + (uint32) sizeof(HnswMorphCacheL2Hdr) + (uint32) l2_bytes <= HNSW_MORPHCACHE_MAX_REC_BYTES)
			{
				memcpy(rec_buf + off, &l2_hdr, sizeof(HnswMorphCacheL2Hdr));
				off += (uint32) sizeof(HnswMorphCacheL2Hdr);
				memcpy(rec_buf + off, l2_plane, (Size) l2_bytes);
				off += (uint32) l2_bytes;
				sp_flags |= HNSW_MORPHCACHE_FLAG_HAS_L2;
			}
			else
				actual_tier = HNSW_MORPHCACHE_TIER_L1;
		}

		if (preserved_adj_len > 0 && off + preserved_adj_len <= HNSW_MORPHCACHE_MAX_REC_BYTES)
		{
			memcpy(rec_buf + off, preserved_adj, preserved_adj_len);
			off += preserved_adj_len;
			rec_adj_cnt = preserved_adj_cnt;
			sp_flags |= HNSW_MORPHCACHE_FLAG_HAS_ADJ;
		}

		if (unlikely(off > HNSW_MORPHCACHE_MAX_REC_BYTES))
			return;
		hdr->frame_word = HnswMorphCachePackFrameWord(off, rec_adj_cnt, sp_flags,
												actual_tier, sq->is_l2,
												num_pca_blocks, block0_i8);

		if (HnswMorphCacheAppendRecord(kh, rec_buf, off,
								 (rec_adj_cnt > 0), actual_tier, true, true))
		{
			hnsw_morphcache_stats.tier_promotions++;
			if (actual_tier == HNSW_MORPHCACHE_TIER_L2)
				hnsw_morphcache_stats.l2_promotions++;
		}
	}
}

/* ============================================================================
 * Stateless Noise-vs-Gap Precision Floor Policy (I/O-Utility CLOCK)
 *
 * Recomputes target_tier = t_safe every 8 queries purely from live per-query
 * telemetry (zero latches, zero cooldowns, zero N dependence):
 *   sqrt(2 ln P) * sigma(t) <= 1.25 * gap
 * Picks the most compact tier t in [min_tier .. max_safe_tier] satisfying the
 * inequality, where max_safe_tier is L1 for dim >= 512 and L2 for dim <= 384.
 * ============================================================================ */

static inline double
HnswMorphCacheEwma(double prev, double sample)
{
	return (prev * 15.0 + sample) * (1.0 / 16.0);
}

static inline double
HnswMorphCacheClampD(double v, double lo, double hi)
{
	if (v < lo)
		return lo;
	if (v > hi)
		return hi;
	return v;
}

void
HnswMorphCacheObserveAdjBytes(uint32 adj_section_bytes)
{
	HnswMorphCacheCtrl *ctrl = hnsw_morphcache_ctrl;
	uint32		prev;
	uint32		next;

	if (ctrl == NULL || adj_section_bytes == 0)
		return;
	prev = pg_atomic_read_u32(&ctrl->avg_adj_bytes);
	next = (uint32) ((((uint64) prev * 15ULL) + (uint64) adj_section_bytes) >> 4);
	if (next < 16U)
		next = 16U;
	pg_atomic_write_u32(&ctrl->avg_adj_bytes, next);
}

void
HnswMorphCacheRecordQueryOutcome(int dim,
						   uint32 code_probes, uint32 code_hits,
						   uint32 adj_probes, uint32 adj_hits,
						   const HnswMorphCacheQueryCostSample *cost)
{
	HnswMorphCacheCtrl *ctrl = hnsw_morphcache_ctrl;
	int			eff_dim;
	uint8		min_tier;
	uint8		max_safe_tier;

	if (ctrl == NULL)
		return;

	eff_dim = Max(dim, HNSW_DIST_FILTER_MIN_DIM);
	min_tier = HnswMorphCacheMinTier(eff_dim);
	max_safe_tier = HNSW_MORPHCACHE_TIER_L1;

	(void) pg_atomic_fetch_add_u64(&ctrl->queries_completed, 1ULL);

	SpinLockAcquire(&ctrl->ctrl_lock);
	{
		HnswMorphCacheUtilityState *st = &ctrl->util;

		st->queries_seen++;

		if (code_probes > 0)
		{
			double		hit = (double) Min(code_hits, code_probes) / (double) code_probes;
			uint32		q16;

			st->ewma_code_hit = st->has_code_hit ? HnswMorphCacheEwma(st->ewma_code_hit, hit) : hit;
			st->has_code_hit = true;
			q16 = (uint32) (HnswMorphCacheClampD(st->ewma_code_hit, 0.0, 1.0) * 65536.0 + 0.5);
			if (q16 > 65536U)
				q16 = 65536U;
			pg_atomic_write_u32(&ctrl->ewma_code_hit_q16, q16);
		}

		if (adj_probes > 0)
		{
			double		hit = (double) Min(adj_hits, adj_probes) / (double) adj_probes;
			uint32		q16;

			st->ewma_adj_hit = st->has_adj_hit ? HnswMorphCacheEwma(st->ewma_adj_hit, hit) : hit;
			st->has_adj_hit = true;
			q16 = (uint32) (HnswMorphCacheClampD(st->ewma_adj_hit, 0.0, 1.0) * 65536.0 + 0.5);
			if (q16 > 65536U)
				q16 = 65536U;
			pg_atomic_write_u32(&ctrl->ewma_adj_hit_q16, q16);
		}

		if (cost != NULL)
		{
			if (cost->code_probes > 0)
				st->ewma_code_probes = st->has_cost_samples
					? HnswMorphCacheEwma(st->ewma_code_probes, (double) cost->code_probes)
					: (double) cost->code_probes;

			if (cost->frontier_gap > 1e-9f && isfinite(cost->frontier_gap))
			{
				double		g = (double) cost->frontier_gap;

				st->ewma_gap = (st->has_cost_samples && st->ewma_gap > 0.0)
					? HnswMorphCacheEwma(st->ewma_gap, g) : g;
				for (int t = 0; t < 4; t++)
				{
					double		s = (cost->cf_sigma[t] > 0.0f) ? (double) cost->cf_sigma[t] : 0.0;

					st->ewma_cf_sigma[t] = st->has_cost_samples
						? HnswMorphCacheEwma(st->ewma_cf_sigma[t], s) : s;
				}
				st->has_cost_samples = true;
			}
		}

		if (st->queries_seen >= 8ULL && (st->queries_seen & 7ULL) == 0)
		{
			uint8		safe_t = Max((uint8) HNSW_MORPHCACHE_TIER_L1, min_tier);

			if (st->has_cost_samples && st->ewma_gap > 1e-9)
			{
				double		p_code = (st->ewma_code_probes > 16.0) ? st->ewma_code_probes : 16.0;
				double		ev_mult = sqrt(2.0 * log(p_code));

				safe_t = max_safe_tier;
				for (uint8 ti = min_tier; ti <= max_safe_tier; ti++)
				{
					if (ev_mult * st->ewma_cf_sigma[ti] <= 1.25 * st->ewma_gap)
					{
						safe_t = ti;
						break;
					}
				}
			}
			pg_atomic_write_u32(&ctrl->target_tier, safe_t);
		}
	}
	SpinLockRelease(&ctrl->ctrl_lock);
}

void
HnswMorphCacheRecordQueryHitRate(uint32 code_probes, uint32 code_hits)
{
	HnswMorphCacheCtrl *ctrl = hnsw_morphcache_ctrl;
	int			dim = (ctrl != NULL) ? (int) ctrl->configured_dim : 1024;

	HnswMorphCacheRecordQueryOutcome(dim, code_probes, code_hits, 0U, 0U, NULL);
}
