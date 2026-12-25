# MorphCache Design in pgvectorfast

MorphCache is pgvectorfast's unified, adaptive shared-memory cache for high-dimensional HNSW search (`dim >= 256`, `vector` and `halfvec`, L2 / inner product / cosine). It is enabled by default (`hnsw.enable_morphcache = on`) and requires no schema changes, index rebuilds, or offline quantization.

## Motivation

Even with Calico's array-based buffer translation, lock-free optimistic reads, and batched `io_uring` prefetching, high-dimensional HNSW search (`256d`–`4096d`) hits two hardware walls:

1. **In memory**, each layer-0 hop evaluates up to `2M` (`32`) full-precision neighbor vectors (`1–16 KiB` each), saturating DRAM bandwidth and LLC capacity.
2. **Larger than memory**, each 8 KiB PostgreSQL page holds only a handful of high-dimensional vectors (one per page at `1536d`), so graph traversal issues hundreds to thousands of random NVMe reads per query.

MorphCache solves both problems by caching compact, variable-precision distance codes and lossless compressed layer-0 adjacency lists side by side in a single shared-memory ring buffer, cutting traversal memory footprint by **20–40×** while verifying top candidates against exact vectors in one final batched pass.

## Shared-Memory Architecture

MorphCache uses the `hnsw.morph_cache_size` shared-memory arena (default `-1`, auto-sized to ~20% of `shared_buffers`; accepts PostgreSQL memory units such as `'512MB'` or `'2GB'`). At postmaster startup, the bulk arena is left untouched on demand-zeroed anonymous shared memory so low-dimensional workloads (`dim < 256`, such as SIFT10M or DEEP10M) pay **zero physical RSS**. On the first `dim >= 256` HNSW query, the arena is partitioned into two lock-free-readable regions:

```text
+--------------------------------------+--------------------------------------------------+-------+
| Region 1: HashDir (<= 16.7% arena)   | Region 2: Byte-Packed Log-Structured Ring (>=83%)| 4 KiB |
| 2-choice 16-way sets (256 B / set)   | [40B Hdr | Top PCA | Res Bits | L2? | EF-Adj?]   | Guard |
+--------------------------------------+--------------------------------------------------+-------+
```

### 1. 2-Choice 16-Way AVX2 `HashDir`

Each `HashDir` bucket (`HnswMorphCacheDirSet`, 256 B = 4 cache lines) stores 16 64-bit tags (`key_hash | 1`) alongside 16 atomic 64-bit packed metadata words:

- `bits 0..46` (47 b): monotonic logical byte offset `ring_off`
- `bits 47..57` (11 b): exact byte length `rec_bytes` (1–2040 B)
- `bit 58` (1 b): `has_adj` (compressed layer-0 adjacency present)
- `bits 59..60` (2 b): precision tier (`0 = Q25`, `1 = Q50`, `2 = L1`, `3 = L2`)
- `bits 61..62` (2 b): 2-bit saturating CLOCK `hits` counter
- `bit 63` (1 b): 1-bit CLOCK `popped` bit (expanded during traversal)

Insertions use **power-of-two-choices** placement across two independent hash buckets (`s1`, `s2`), sustaining >90% directory occupancy with negligible conflict evictions. Lookups scan 16 tags with two AVX2 `_mm256_cmpeq_epi64` / `_mm256_movemask_pd` comparisons and read `meta` lock-free. Once `hits` saturates at `3`, hot hubs perform zero atomic RMW traffic on reads.

### 2. Byte-Packed Log-Structured Ring

Records are appended sequentially at 1-byte granularity with zero internal fragmentation:

```text
[40B HnswMorphCacheRecHdr]
[optional 4B dot_x_mu (L2 only)]
[optional 0..5 adaptive 32-dim PCA blocks]
[residual bitplane: Q25 / Q50 / L1 bytes]
[optional L2 section: 8B HnswMorphCacheL2Hdr + L1-sized 2nd bitplane]
[optional Adj section: 6B HnswMorphCacheAdjHdr + Elias-Fano bitvectors]
```

A writer holds `ctrl->ring_lock` only while advancing `tail_off` (with CLOCK rescue/demotion), copying the pre-encoded local record into the ring, and updating `HashDir`. Encoding and Elias-Fano compression happen entirely lock-free in backend-local stack buffers.

### 3. Lock-Free Reads and Write/VACUUM Coherence

Readers never acquire `ring_lock`:

- **Ring reclamation safety**: A 64 KiB quarantine guard band separates `head_off` from `tail_off` (plus a 4 KiB zero-filled tail guard past `ring_cap` for safe SIMD over-reads). After reading a record, the reader executes a read barrier and re-checks `ring_off >= tail_off`; if reclaimed concurrently, the lookup falls back seamlessly to the Calico / PostgreSQL buffer read path.
- **DML & VACUUM coherence (`blk_gen`)**: A 4096-entry striped table of 64-bit per-block generation counters (`hnsw_dist_filter_blk_gen`) is incremented around every HNSW element or neighbor page mutation (INSERT, UPDATE, DELETE, VACUUM). Every cached record embeds `elem_gen16` (and `nb_gen16` inside `HnswMorphCacheAdjHdr`). Readers validate `blk_gen` lock-free after decoding; stale records are transparently ignored and refreshed from disk, ensuring deleted or updated tuples are never returned.

## Adaptive Spectral-Split Codec (`Q25` / `Q50` / `L1` / `L2`)

Real embedding distributions vary widely—from strongly low-rank LLM/image embeddings (DBpedia, Fashion-MNIST) to nearly isotropic vectors (NYTimes). MorphCache adapts its representation online without offline training:

1. **Online Spectral Calibration**: Each high-dimensional relation maintains a 512-vector reservoir in shared memory. Using held-out variance validation and reverse water-filling, MorphCache selects `0..5` 32-dimensional principal component blocks (`34 B` signed `i8` for block 0 when dominant, `18 B` `4-bit` for subsequent blocks) and optional mean centering (`mu`). On isotropic datasets where PCA does not improve accuracy per byte, the energy gate sets `pca_blocks = 0`, storing zero subspace overhead. Epoch tags (`ep8`) allow concurrent queries to evaluate older records cleanly during basis updates.
2. **Prefix-Compatible Rotated Residuals**: The orthogonal residual is rotated with a fast Walsh-Hadamard transform (FWHT) and quantized into four prefix-compatible tiers:
   - **`Q25` (0.25 bits/dim, `padded >= 768`)**: first 1/4 of the rotated 1-bit residual plane.
   - **`Q50` (0.50 bits/dim, `padded >= 512`)**: first 1/2 of the rotated 1-bit residual plane.
   - **`L1` (1.00 bits/dim)**: full rotated 1-bit residual plane.
   - **`L2` (2.00 bits/dim)**: `L1` plus a Gaussian Lloyd-Max (`0.9816 σ`) second bitplane.
3. **Zero-I/O In-RAM Demotion**: Because `Q25 ⊂ Q50 ⊂ L1 ⊂ L2` are exact byte prefixes, downgrading a record in RAM simply copies the shorter prefix and adjusts `scale_res *= old_res_len / new_res_len`—requiring zero disk I/O and zero vector re-encoding.
4. **Progressive AVX2 / AVX-VNNI Screening**: `HnswMorphCacheEvalHitBatch` scores resident code hits directly from the ring with zero `memcpy`, using progressive 0.5-bit early-exit on `L1`/`L2` records and lazily reading the `L2` second plane only for candidates within `2σ` of the beam cutoff. On cache misses, asynchronous `io_uring` reads are submitted **before** scoring hits, overlapping NVMe latency with SIMD evaluation.

## Lossless Elias-Fano Layer-0 Adjacency Compression

In larger-than-memory workloads, once neighbor distance codes fit in RAM, graph-hop neighbor list reads (`neighborPage`) become the dominant sequential I/O bottleneck. MorphCache caches exact layer-0 neighbor TIDs (`(blkno << 16) | offno`) inline after the distance code:

- Neighbor TIDs are sorted, compacted by dynamic `off_shift` (`ceil(log2(max_offno))`), and encoded with Elias-Fano unary upper + packed lower bitvectors (`6 B` header + bitvectors, typically ~55–90 B per 32-neighbor list vs 192 B uncompressed).
- Decoding runs in-place from the ring using hardware `tzcnt` (`__builtin_ctzll`) and verifies `nb_gen16` against `blk_gen[neighborPage]`.
- **Zero-re-encode upgrade**: When a popped node hits its distance code in MorphCache but misses its adjacency list (`has_adj = false`), `HnswMorphCacheUpgradeAdjFromCopy` reads only `neighborPage` and appends the compressed Elias-Fano block directly onto the cached code bytes—avoiding both vector-page I/O and code re-encoding.

## Stateless Noise-vs-Gap I/O-Utility CLOCK Policy

MorphCache requires no tuning knobs for dataset size `N`, cache budget, or workload skew. It pairs a stateless precision-floor rule with 1-rung-per-wrap CLOCK degradation over the existing `HashDir` recency bits (`hits`, `popped`):

### 1. Noise-vs-Gap Precision Floor (`t_safe`)

Every 8 queries, MorphCache recomputes `target_tier = t_safe` directly from live per-query EWMAs of neighbor probes `P`, frontier distance gap $\Delta_{\text{gap}} = d_{L-1} - d_{k-1}$, and counterfactual per-tier error standard deviations $\sigma(t)$ (measured for free over the final traversal beam with zero extra distance evaluations). It chooses the most compact tier $t \in [\text{min\_tier}, L1]$ satisfying:

$$\sqrt{2 \ln P} \cdot \sigma(t) \le 1.25 \cdot \Delta_{\text{gap}}$$

- Easy/clustered datasets with wide frontier gaps automatically select compact sub-bit tiers (`Q25` or `Q50`), freeing space for more codes and `EF-Adj`.
- Tight-gap datasets hold higher precision (`Q50` or `L1`) to prevent beam distortion and excess final reranking.
- Under code-coverage pressure (`CodeHit < 98%` after ring wraparound), `policy_floor` temporarily drops to `min_tier` (`Q25` for `padded >= 768`, `Q50` for `padded >= 512`, `L1` for `dim <= 384`) so code coverage is protected first.

### 2. Utility-Ordered 1-Rung-Per-Wrap CLOCK Reclamation

When appending to a full ring advances `tail_off`, live records encountered by the CLOCK sweep degrade in reverse order of I/O utility purely in RAM instead of being evicted in one step:

1. **Shed excess precision above `policy_floor`**: Records above `policy_floor` step down one tier per wrap (`L2 → L1 → Q50 → Q25`) while keeping `EF-Adj`.
2. **Shed cold adjacency**: Records already at `policy_floor` that were not expanded since the last sweep (`!popped`) drop `EF-Adj` while keeping their distance code.
3. **Compact cold leaves**: Unhit (`hits == 0`) code-only leaves step down one tier per wrap to `min_tier` before eviction, maximizing `CodeHit`.
4. **Evict last**: Only unhit code-only leaves already at `min_tier` are evicted.

On every wrap, `popped` is cleared (1-bit CLOCK) and `hits` decays by `hits >>= 1`.

### 3. Single-Batch Exact Final Reranking

After layer-0 traversal completes, MorphCache sorts the working beam and issues **one** batched `io_uring` + AVX2 X4 exact-distance verification pass covering:

- the top `core_k = max(16, ef_search / 5)` candidates, plus
- every remaining candidate whose lower confidence bound $\hat{d}_i - 2\sigma_i$ falls within the $k$-th smallest upper confidence bound $\text{UCB}_k = \text{kth\_smallest}(\hat{d}_j + 2\sigma_j)$.

Using the $k$-th smallest UCB prevents under-reranking in mixed exact/approximate beams (where an exact disk miss has $\sigma = 0$ while approximate hits have $\sigma > 0$). Verified top-$k$ winners piggyback free tier promotions when headroom permits.

## Configuration and Observability

| Parameter | Context | Default | Description |
| --- | --- | --- | --- |
| `hnsw.enable_morphcache` | Session / User | `on` | Enables MorphCache for `dim >= 256` HNSW layer-0 search (`vector` and `halfvec`). |
| `hnsw.morph_cache_size` | Postmaster | `-1` | Shared-memory budget for MorphCache (accepts PostgreSQL memory units such as `'512MB'` or `'2GB'`; `-1` auto-sizes to ~20% of `shared_buffers`, `0` disables). |
| `hnsw.enable_dist_filter` | Session / User | `on` | Fallback distance-filter cache when `hnsw.enable_morphcache = off`. |
| `hnsw.dist_filter_mode` | Session / User | `bitplane` | Coding scheme used when `hnsw.enable_morphcache = off` (`bitplane`, `rabitq`, `rabitq_ssd`, `exrabitq_2b`, `exrabitq_4b`, `morphcache`). |

Inspect live MorphCache telemetry for the current backend and shared ring via `calico.pool_statistics()`:

```sql
SELECT jsonb_pretty(calico.pool_statistics()->'morphcache');
```

Key fields include:

- `dir_sets`, `ring_cap`: sized `HashDir` buckets and ring buffer capacity in bytes.
- `ewma_hit_pct`, `ewma_adj_hit_pct`: live EWMA code-hit and layer-0 adjacency-hit percentages.
- `target_tier`: current stateless precision floor `t_safe` (`0 = Q25`, `1 = Q50`, `2 = L1`).
- `avg_adj_bytes`: running average Elias-Fano adjacency size in bytes.
- `code_probes`, `code_hits`, `adj_probes`, `adj_hits`, `trav_misses`, `rerank_verified`: per-backend search counters.
- `subbit_evals`, `l2_evals`, `rescues`, `demotions`, `tier_promotions`, `zero_reencode_reuses`: adaptive tiering and CLOCK lifecycle counters.
