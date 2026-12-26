# Detailed Benchmark Results

The unfiltered HNSW comparison covers five datasets across low- and
high-dimensional embeddings: SIFT10M (10M vectors, 128D), DEEP10M (10M vectors,
96D), DPR1M (1M vectors, 768D), Cohere1M (1M vectors, 1,024D), and DBpedia
(975,000 vectors, 1,536D). The high-dimensional runs (DPR1M, Cohere1M, and
DBpedia) use pgvectorfast with MorphCache enabled by default
(`hnsw.enable_morphcache = on`). The SIFT10M and DEEP10M results use
pgvectorfast 0.2.1 (MorphCache activates for `dim >= 256` and leaves `< 256D`
workloads unaffected, with zero physical RSS overhead). All five compare
upstream pgvector 0.8.7, Chroma 1.5.9, and Qdrant 1.20.1.

The README figures use Chroma's 16 GiB in-memory results and 2 GiB runs with
16 GiB of NVMe-backed swap. The other engines use the same RAM caps without swap.

## HNSW setup

- Hardware: Intel Core i9-13900K, 62 GiB host RAM, Samsung 980 PRO NVMe.
- Each service has one pinned server CPU, one client on a separate CPU, and
  one outstanding query. Both PostgreSQL variants use PostgreSQL 18.7.
- Indexes use float32 vectors, `M=16`, and `ef_construction=64`. SIFT10M and
  DEEP10M use L2 distance, DPR1M uses inner-product distance, and Cohere1M and
  DBpedia use cosine distance. The PostgreSQL variants share an identical
  float32 heap/index snapshot; pgvectorfast enables MorphCache automatically in
  shared memory for `dim >= 256` (`hnsw.enable_morphcache = on`, using default
  auto-sizing at 16 GiB RAM and `hnsw.morph_cache_size = '416MB'` with
  `shared_buffers = '1536MB'` at 2 GiB RAM, peaking at `1,946–2,013 MiB` with
  zero swap). Chroma builds float32 HNSW graphs on all five datasets. Qdrant
  uses float32 HNSW on SIFT10M and DEEP10M, and enables 1-bit Binary
  Quantization (`always_ram=True`, exact float32 `rescore=True`, calibrated
  `oversampling`: `20` on DPR1M, `30` on Cohere1M, `10` on DBpedia) on the
  three high-dimensional datasets.
- Total service memory, including file cache, is limited to **16 GiB** in memory
  and **2 GiB** for the larger-than-memory runs. Chroma uses up to 16 GiB of
  NVMe-backed swap in its larger-than-memory results. PostgreSQL uses 14 GiB
  and 1536 MiB of shared buffers, respectively, plus `io_uring` and direct data
  I/O. Files from the preceding service are evicted from its cache before
  starting the next cgroup.
- A fixed random permutation (NumPy seed `20261115`) sets the query order for
  each dataset. SIFT10M and DEEP10M use 4,000 calibration queries and 6,000
  in-memory timing queries. DPR1M, Cohere1M, and DBpedia use 2,000 calibration
  queries and 3,000 in-memory timing queries. The first 1,000 of the in-memory
  timing queries are used under the 2 GiB cap. In-memory runs warm up with the
  first half of the calibration queries (`2,000` for SIFT10M/DEEP10M, `1,000`
  for DPR1M/Cohere1M/DBpedia); 2 GiB larger-than-memory runs on DPR1M, Cohere1M,
  and DBpedia warm up with all `5,000` dataset queries across every engine
  (`2,000` for SIFT10M/DEEP10M). The smallest `ef_search` that reaches
  the dataset's calibration target is selected. The targets are 0.9336 for
  SIFT10M, 0.8712 for DEEP10M, and 0.95 for DPR1M, Cohere1M, and DBpedia. The
  tables report actual timed-query recall.
- Each run executes three repeats; the first repeat is discarded as warmup, and
  results report the mean of the two warm repeats (chart error bars show their
  range). Latency includes the native client API
  call: prepared binary psycopg queries for PostgreSQL, gRPC for Qdrant, and
  HTTP for Chroma. QPS is `1000 / mean_latency_ms`; recall checks and result
  hashing are outside the timer. Index builds are paused during timings.
- Larger-than-memory results require physical NVMe reads during the timed
  queries. The raw results include cgroup memory and I/O counters and Calico
  mapping checks.

See the [runner and reproduction instructions](bench/hnsw/README.md) and
[raw results](bench/hnsw/results) for calibration trials, all timing repeats,
image identities, and environment details.

## HNSW summary

- At 16 GiB RAM, pgvectorfast delivers **5.34×** the throughput of upstream
  pgvector on SIFT10M, **5.90×** on DEEP10M, **4.64×** on DPR1M, **4.76×** on
  Cohere1M, and **6.07×** on DBpedia.
- At 2 GiB RAM, pgvectorfast delivers **5.67×** the throughput of upstream
  pgvector on SIFT10M, **5.90×** on DEEP10M, **220.4×** on DPR1M, **397.3×** on
  Cohere1M, and **363.4×** on DBpedia — and **1.10×–3.54×** the throughput of
  Qdrant (with Binary Quantization) on the high-dimensional datasets.

## Search calibration

| Dataset | System | ef_search | Calibration Recall@10 |
| --- | --- | ---: | ---: |
| SIFT10M | pgvector | 40 | 0.93388 |
| SIFT10M | pgvectorfast | 40 | 0.93388 |
| SIFT10M | Chroma | 61 | 0.93415 |
| SIFT10M | Qdrant | 35 | 0.93458 |
| DEEP10M | pgvector | 39 | 0.87320 |
| DEEP10M | pgvectorfast | 39 | 0.87315 |
| DEEP10M | Chroma | 59 | 0.87275 |
| DEEP10M | Qdrant | 34 | 0.87262 |
| DPR1M | pgvector | 275 | 0.95015 |
| DPR1M | pgvectorfast | 264 | 0.95030 |
| DPR1M | Chroma | 461 | 0.95000 |
| DPR1M | Qdrant | 308 (BQ, ov=20) | 0.95000 |
| Cohere1M | pgvector | 94 | 0.95000 |
| Cohere1M | pgvectorfast | 84 | 0.95020 |
| Cohere1M | Chroma | 132 | 0.95035 |
| Cohere1M | Qdrant | 10 (BQ, ov=30) | 0.95375 |
| DBpedia | pgvector | 76 | 0.95010 |
| DBpedia | pgvectorfast | 74 | 0.95020 |
| DBpedia | Chroma | 119 | 0.95070 |
| DBpedia | Qdrant | 106 (BQ, ov=10) | 0.95010 |

## In-Memory HNSW (16 GiB RAM)

| Dataset | System | ef_search | Recall@10 | QPS | Mean (ms) | P95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SIFT10M | pgvector | 40 | 0.9334 | 927.7 | 1.078 | 1.458 |
| SIFT10M | pgvectorfast | 40 | 0.9334 | 4,951.7 | 0.202 | 0.248 |
| SIFT10M | Chroma | 61 | 0.9335 | 854.2 | 1.171 | 1.291 |
| SIFT10M | Qdrant | 35 | 0.9335 | 1,673.5 | 0.598 | 0.673 |
| DEEP10M | pgvector | 39 | 0.8655 | 835.0 | 1.198 | 1.560 |
| DEEP10M | pgvectorfast | 39 | 0.8656 | 4,928.6 | 0.203 | 0.245 |
| DEEP10M | Chroma | 59 | 0.8664 | 850.5 | 1.176 | 1.290 |
| DEEP10M | Qdrant | 34 | 0.8673 | 1,652.2 | 0.605 | 0.676 |
| DPR1M | pgvector | 275 | 0.9521 | 365.7 | 2.735 | 4.196 |
| DPR1M | pgvectorfast | 264 | 0.9536 | 1,695.1 | 0.590 | 0.812 |
| DPR1M | Chroma | 461 | 0.9553 | 594.3 | 1.683 | 2.170 |
| DPR1M | Qdrant | 308 (BQ, ov=20) | 0.9469 | 1,767.7 | 0.566 | 0.638 |
| Cohere1M | pgvector | 94 | 0.9519 | 538.5 | 1.857 | 2.454 |
| Cohere1M | pgvectorfast | 84 | 0.9529 | 2,562.9 | 0.391 | 0.569 |
| Cohere1M | Chroma | 132 | 0.9535 | 716.3 | 1.396 | 1.633 |
| Cohere1M | Qdrant | 10 (BQ, ov=30) | 0.9549 | 1,422.5 | 0.703 | 0.766 |
| DBpedia | pgvector | 76 | 0.9461 | 444.0 | 2.253 | 3.103 |
| DBpedia | pgvectorfast | 74 | 0.9504 | 2,695.0 | 0.372 | 0.511 |
| DBpedia | Chroma | 119 | 0.9469 | 418.2 | 2.391 | 2.853 |
| DBpedia | Qdrant | 106 (BQ, ov=10) | 0.9467 | 1,995.9 | 0.501 | 0.560 |

## Larger-Than-Memory HNSW (2 GiB RAM)

| Dataset | System | ef_search | Recall@10 | QPS | Mean (ms) | P95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SIFT10M | pgvector | 40 | 0.9356 | 11.4 | 87.852 | 129.208 |
| SIFT10M | pgvectorfast | 40 | 0.9355 | 64.5 | 15.496 | 19.934 |
| SIFT10M | Chroma | 61 | 0.9339 | 14.1 | 70.712 | 110.369 |
| SIFT10M | Qdrant | 35 | 0.9372 | 21.4 | 46.755 | 75.079 |
| DEEP10M | pgvector | 39 | 0.8753 | 10.4 | 96.417 | 127.437 |
| DEEP10M | pgvectorfast | 39 | 0.8753 | 61.2 | 16.335 | 19.973 |
| DEEP10M | Chroma | 59 | 0.8749 | 13.6 | 73.486 | 95.977 |
| DEEP10M | Qdrant | 34 | 0.8779 | 17.9 | 55.976 | 74.427 |
| DPR1M | pgvector | 275 | 0.9506 | 7.1 | 140.859 | 274.104 |
| DPR1M | pgvectorfast | 264 | 0.9523 | 1,564.5 | 0.648 | 0.975 |
| DPR1M | Chroma | 461 | 0.9491 | 12.8 | 78.252 | 162.427 |
| DPR1M | Qdrant | 308 (BQ, ov=20) | 0.9470 | 1,424.8 | 0.722 | 1.146 |
| Cohere1M | pgvector | 94 | 0.9525 | 5.9 | 169.685 | 268.375 |
| Cohere1M | pgvectorfast | 84 | 0.9461 | 2,341.3 | 0.442 | 0.696 |
| Cohere1M | Chroma | 132 | 0.9552 | 6.4 | 155.043 | 237.180 |
| Cohere1M | Qdrant | 10 (BQ, ov=30) | 0.9556 | 662.3 | 2.397 | 4.766 |
| DBpedia | pgvector | 76 | 0.9449 | 7.0 | 141.873 | 211.159 |
| DBpedia | pgvectorfast | 74 | 0.9460 | 2,561.6 | 0.394 | 0.608 |
| DBpedia | Chroma | 119 | 0.9469 | 5.1 | 196.668 | 293.839 |
| DBpedia | Qdrant | 106 (BQ, ov=10) | 0.9431 | 1,130.4 | 1.338 | 3.032 |

## Chroma with OS Paging

The 2 GiB Chroma runs used a 16 GiB NVMe-backed swap allowance. The table shows
swap in use after the third repeat and physical reads across all timed repeats.

| Dataset | Swap in use (GiB) | Timed physical reads (GiB) |
| --- | ---: | ---: |
| SIFT10M | 7.22 | 10.15 |
| DEEP10M | 6.00 | 10.45 |
| DPR1M | 2.12 | 12.35 |
| Cohere1M | 2.74 | 31.49 |
| DBpedia | 4.56 | 46.77 |

[Raw paging results and environment](bench/hnsw/results/chroma-paging) include
actual cgroup limits, swap usage, page-fault counts, I/O counters, and all three
repeats. See the [paging command](bench/hnsw/README.md#run) to reproduce the run.

## IVFFlat Vector Search (`shared_buffers = 32 GB`)

Even without HNSW-specific optimistic read or graph prefetch paths, replacing PostgreSQL's shared buffer lookup hash table reduces query latency for IVFFlat scans:

| Dataset | Dimensions | Recall | Stock `pgvector` Median (ms) | `pgvectorfast` Median (ms) | Latency Reduction |
| --- | --- | --- | --- | --- | --- |
| `DBPedia OpenAI-1M` | 1536 | `Recall@3 = 0.91` | 8.62 | **6.27** | **-27.3%** |
| `GIST1M` | 960 | `Recall@3 = 0.87` | 18.63 | **15.37** | **-17.5%** |

## Analytical Scans & Joins (`shared_buffers = 128 GB`)

Because `CALL calico.activate()` upgrades PostgreSQL's shared buffer pool for all relations in the instance, standard SQL analytical queries also benefit across row widths from `128 B` to `6144 B` (`1.03x`–`1.17x` at `128 B`, scaling up to `2.99x` at `6144 B`):

| PostgreSQL Operator | Speedup vs. Stock PostgreSQL (`6144 B` Rows) |
| --- | --- |
| Sequential Scan | **2.99x** |
| Hash Join | **2.34x** |
| Merge Join | **1.88x** |
| Nested Loop Join | **1.78x** |
| Indexed Nested Loop Join | **1.52x** |

## Filtered Vector Search: ArXiv

On ArXiv's balanced mix of filters, optimized pgvectorfast delivers
**4.63x** the throughput at **16 GiB RAM** and **9.29x** at **2 GiB RAM**.
Balanced Recall@10 differs by less than 0.04 percentage points at either RAM
budget, and both builds return the same number of results for each query.

The figures compare upstream pgvector 0.8.7 with the optimized
`perf/filtered-fast-paths` build of pgvectorfast (`42993e12`) on PostgreSQL 18.7.
ArXiv contains 2,138,591 384-dimensional vectors with cosine distance and category,
submitter, and update-date filters. The workload uses the published query
predicates and filtered ground truth.

Both implementations query the same physical HNSW graph and heap, with metadata
indexes available to PostgreSQL. The planner chooses the access path for each
query. HNSW uses iterative relaxed-order scans, retrieving up to 50 filtered
candidates and sorting them to return the nearest 10. Search budgets are selected
on separate calibration queries to reach at least 95% mean recall in each filter
type; the tables below report the actual held-out recall and result completeness.

Each engine has one pinned server CPU, a separate client CPU, and one outstanding
query. The memory limits are 16 GiB and 2 GiB RAM. Every case
allows an additional 16 GiB of NVMe-backed swap. Limits include file cache.
The 16 GiB runs prewarm the benchmark relations. The 2 GiB runs use 1536 MiB
shared buffers and are checked for physical NVMe reads during timing.

Results are medians of three repeats. Each larger-memory repeat has 300 held-out
queries per filter type; each 2 GiB repeat uses a fixed subset of 100 per type.
The same queries and order are used for both implementations. The balanced mix
gives each filter type equal query counts. QPS includes client API latency.

| Dataset | RAM | Filter | pgvector QPS | pgvectorfast QPS | Speedup | Recall@10 (stock / fast) | Full top-10 (%) (stock / fast) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| arxiv | 16 GiB | Category | 6.16 | 28.70 | 4.66x | 0.9333 / 0.9330 | 99.7 / 99.7 |
| arxiv | 16 GiB | Date range | 145.66 | 648.48 | 4.45x | 0.9783 / 0.9783 | 100.0 / 100.0 |
| arxiv | 16 GiB | Submitter | 2689.59 | 3420.99 | 1.27x | 1.0000 / 1.0000 | 100.0 / 100.0 |
| arxiv | 16 GiB | Balanced mix | 17.68 | 81.81 | 4.63x | 0.9706 / 0.9704 | 99.9 / 99.9 |
| arxiv | 2 GiB | Category | 0.08 | 0.75 | 9.26x | 0.9280 / 0.9270 | 99.0 / 99.0 |
| arxiv | 2 GiB | Date range | 1.87 | 20.19 | 10.82x | 0.9670 / 0.9670 | 100.0 / 100.0 |
| arxiv | 2 GiB | Submitter | 153.93 | 210.29 | 1.37x | 1.0000 / 1.0000 | 100.0 / 100.0 |
| arxiv | 2 GiB | Balanced mix | 0.23 | 2.15 | 9.29x | 0.9650 / 0.9647 | 99.7 / 99.7 |

A full top-10 means the query returned all ten requested neighbors. Recall is
measured against the exact top ten neighbors satisfying the predicate.
Speedup varies with filter type and PostgreSQL's chosen execution plan.
Both implementations chose the same plans: all date-range queries used HNSW,
all submitter queries used the metadata B-tree, and category queries mixed HNSW
with the metadata GIN index. HNSW handled 153 of 300 category queries in the
16 GiB sample and 58 of 100 in the 2 GiB sample.

Neither implementation read data from disk during the prewarmed 16 GiB timings.
Across the three 2 GiB repeats, pgvector read 193.23 GiB and pgvectorfast read
198.58 GiB from storage. Neither run had an OOM event. The shared search settings
were `hnsw.ef_search = 200` and `hnsw.max_scan_tuples = 200000`.

[Runner and reproduction instructions](bench/filtered/README.md) ·
[Per-repeat QPS used in the figures](bench/figure_data.json)
