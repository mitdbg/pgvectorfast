# Detailed Benchmark Results

The unfiltered HNSW comparison covers SIFT10M (10M vectors, 128D), DEEP10M
(10M vectors, 96D), and DBpedia (975,000 vectors, 1,536D). The DBpedia results
use pgvectorfast 0.2.2. The SIFT10M and DEEP10M results use pgvectorfast 0.2.1.
All three compare upstream pgvector 0.8.7, Chroma 1.5.9, and Qdrant 1.20.1.

The README figures use Chroma's 16 GiB in-memory results and 2 GiB runs with
16 GiB of NVMe-backed swap. The other engines use the same RAM caps without swap.

## HNSW setup

- Hardware: Intel Core i9-13900K, 62 GiB host RAM, Samsung 980 PRO NVMe.
- Each service has one pinned server CPU, one client on a separate CPU, and
  one outstanding query. Both PostgreSQL variants use PostgreSQL 18.7.
- Indexes use float32 vectors, `M=16`, and `ef_construction=64`, without
  quantization. SIFT10M and DEEP10M use L2 distance, and DBpedia uses cosine
  distance. The PostgreSQL variants share an identical heap/index
  snapshot. Chroma and Qdrant build their own HNSW graphs from the same vectors.
- Total service memory, including file cache, is limited to **16 GiB** in memory
  and **2 GiB** for the larger-than-memory runs. Chroma uses up to 16 GiB of
  NVMe-backed swap in its larger-than-memory results. PostgreSQL uses 14 GiB
  and 1536 MiB of shared buffers, respectively, plus `io_uring` and direct data
  I/O. Files from the preceding service are evicted from its cache before
  starting the next cgroup.
- A fixed random permutation (NumPy seed `20261115`) sets the query order for
  each dataset. SIFT10M and DEEP10M use 4,000 calibration queries and 6,000
  in-memory timing queries. DBpedia uses 2,000 calibration queries and 3,000
  in-memory timing queries. The first 1,000 of the in-memory timing queries are
  used under the 2 GiB cap. Each service warms up with the first half of the
  calibration queries. The smallest `ef_search` that reaches the dataset's
  calibration target is selected. The targets are 0.9336 for SIFT10M, 0.8712
  for DEEP10M, and 0.95 for DBpedia. The tables report actual timed-query recall.
- Results are medians of three repeats; chart error bars show their full range.
  Latency includes the native client API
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

- At 16 GiB RAM, pgvectorfast delivers **5.32×** the throughput of upstream
  pgvector on SIFT10M, **5.88×** on DEEP10M, and **2.49×** on DBpedia.
- At 2 GiB RAM, pgvectorfast delivers **5.70×** the throughput of upstream
  pgvector on SIFT10M, **5.91×** on DEEP10M, and **4.97×** on DBpedia.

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
| DBpedia | pgvector | 76 | 0.95010 |
| DBpedia | pgvectorfast | 76 | 0.95010 |
| DBpedia | Chroma | 119 | 0.95070 |
| DBpedia | Qdrant | 52 | 0.95050 |

## In-Memory HNSW (16 GiB RAM)

| Dataset | System | ef_search | Recall@10 | QPS | Mean (ms) | P95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SIFT10M | pgvector | 40 | 0.9334 | 927.0 | 1.079 | 1.460 |
| SIFT10M | pgvectorfast | 40 | 0.9334 | 4,933.1 | 0.203 | 0.250 |
| SIFT10M | Chroma | 61 | 0.9335 | 855.1 | 1.169 | 1.288 |
| SIFT10M | Qdrant | 35 | 0.9335 | 1,668.5 | 0.599 | 0.675 |
| DEEP10M | pgvector | 39 | 0.8655 | 836.1 | 1.196 | 1.550 |
| DEEP10M | pgvectorfast | 39 | 0.8656 | 4,913.3 | 0.204 | 0.245 |
| DEEP10M | Chroma | 59 | 0.8664 | 856.7 | 1.167 | 1.283 |
| DEEP10M | Qdrant | 34 | 0.8673 | 1,659.1 | 0.603 | 0.668 |
| DBpedia | pgvector | 76 | 0.9461 | 439.0 | 2.278 | 3.161 |
| DBpedia | pgvectorfast | 76 | 0.9461 | 1,093.8 | 0.914 | 1.222 |
| DBpedia | Chroma | 119 | 0.9469 | 422.6 | 2.366 | 2.835 |
| DBpedia | Qdrant | 52 | 0.9477 | 811.8 | 1.232 | 1.469 |

## Larger-Than-Memory HNSW (2 GiB RAM)

| Dataset | System | ef_search | Recall@10 | QPS | Mean (ms) | P95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SIFT10M | pgvector | 40 | 0.9356 | 11.4 | 87.668 | 129.250 |
| SIFT10M | pgvectorfast | 40 | 0.9355 | 65.0 | 15.393 | 19.753 |
| SIFT10M | Chroma | 61 | 0.9339 | 14.2 | 70.431 | 108.953 |
| SIFT10M | Qdrant | 35 | 0.9372 | 21.2 | 47.240 | 74.524 |
| DEEP10M | pgvector | 39 | 0.8753 | 10.4 | 96.219 | 127.511 |
| DEEP10M | pgvectorfast | 39 | 0.8753 | 61.4 | 16.294 | 19.903 |
| DEEP10M | Chroma | 59 | 0.8749 | 13.6 | 73.312 | 95.622 |
| DEEP10M | Qdrant | 34 | 0.8779 | 17.9 | 55.917 | 74.860 |
| DBpedia | pgvector | 76 | 0.9458 | 8.3 | 120.473 | 184.135 |
| DBpedia | pgvectorfast | 76 | 0.9458 | 41.2 | 24.248 | 31.010 |
| DBpedia | Chroma | 119 | 0.9442 | 6.0 | 166.471 | 248.142 |
| DBpedia | Qdrant | 52 | 0.9449 | 9.8 | 102.190 | 144.101 |

## Chroma with OS Paging

The 2 GiB Chroma runs used a 16 GiB NVMe-backed swap allowance. The table shows
swap in use after the third repeat and physical reads across all timed repeats.

| Dataset | Swap in use (GiB) | Timed physical reads (GiB) |
| --- | ---: | ---: |
| SIFT10M | 7.22 | 10.15 |
| DEEP10M | 6.00 | 10.45 |
| DBpedia | 4.59 | 46.64 |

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
