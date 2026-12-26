## inmem

| Dataset | System | ef_search | Recall@10 | QPS | Mean (ms) | P95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SIFT10M | pgvector | 40 | 0.9334 | 927.7 | 1.078 | 1.458 |
| SIFT10M | pgvectorfast | 40 | 0.9334 | 4,951.7 | 0.202 | 0.248 |
| SIFT10M | Chroma | 61 | 0.9335 | 847.4 | 1.180 | 1.296 |
| SIFT10M | Qdrant | 35 | 0.9335 | 1,673.5 | 0.598 | 0.673 |
| DEEP10M | pgvector | 39 | 0.8655 | 835.0 | 1.198 | 1.560 |
| DEEP10M | pgvectorfast | 39 | 0.8656 | 4,928.6 | 0.203 | 0.245 |
| DEEP10M | Chroma | 59 | 0.8664 | 860.1 | 1.163 | 1.289 |
| DEEP10M | Qdrant | 34 | 0.8673 | 1,652.2 | 0.605 | 0.676 |
| DPR1M | pgvector | 275 | 0.9521 | 365.7 | 2.735 | 4.196 |
| DPR1M | pgvectorfast | 264 | 0.9536 | 1,695.1 | 0.590 | 0.812 |
| DPR1M | Chroma | 461 | 0.9553 | 594.3 | 1.683 | 2.170 |
| DPR1M | Qdrant | 308 | 0.9469 | 1,767.7 | 0.566 | 0.638 |
| Cohere1M | pgvector | 94 | 0.9519 | 538.5 | 1.857 | 2.454 |
| Cohere1M | pgvectorfast | 84 | 0.9529 | 2,562.9 | 0.391 | 0.569 |
| Cohere1M | Chroma | 132 | 0.9535 | 716.3 | 1.396 | 1.633 |
| Cohere1M | Qdrant | 10 | 0.9549 | 1,422.5 | 0.703 | 0.766 |
| DBpedia | pgvector | 76 | 0.9461 | 444.0 | 2.253 | 3.103 |
| DBpedia | pgvectorfast | 74 | 0.9504 | 2,695.0 | 0.372 | 0.511 |
| DBpedia | Chroma | 119 | 0.9469 | 418.2 | 2.391 | 2.853 |
| DBpedia | Qdrant | 106 | 0.9467 | 1,995.9 | 0.501 | 0.560 |

## oom

| Dataset | System | ef_search | Recall@10 | QPS | Mean (ms) | P95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SIFT10M | pgvector | 40 | 0.9356 | 11.4 | 87.852 | 129.208 |
| SIFT10M | pgvectorfast | 40 | 0.9355 | 64.5 | 15.496 | 19.934 |
| SIFT10M | Chroma | 61 | — | OOM at 2 GiB | — | — |
| SIFT10M | Qdrant | 35 | 0.9372 | 21.4 | 46.755 | 75.079 |
| DEEP10M | pgvector | 39 | 0.8753 | 10.4 | 96.417 | 127.437 |
| DEEP10M | pgvectorfast | 39 | 0.8753 | 61.2 | 16.335 | 19.973 |
| DEEP10M | Chroma | 59 | — | OOM at 2 GiB | — | — |
| DEEP10M | Qdrant | 34 | 0.8779 | 17.9 | 55.976 | 74.427 |
| DPR1M | pgvector | 275 | 0.9506 | 7.1 | 140.859 | 274.104 |
| DPR1M | pgvectorfast | 264 | 0.9523 | 1,564.5 | 0.648 | 0.975 |
| DPR1M | Chroma | 461 | 0.9491 | 12.8 | 78.252 | 162.427 |
| DPR1M | Qdrant | 308 | 0.9470 | 1,424.8 | 0.722 | 1.146 |
| Cohere1M | pgvector | 94 | 0.9525 | 5.9 | 169.685 | 268.375 |
| Cohere1M | pgvectorfast | 84 | 0.9461 | 2,341.3 | 0.442 | 0.696 |
| Cohere1M | Chroma | 132 | 0.9552 | 6.4 | 155.043 | 237.180 |
| Cohere1M | Qdrant | 10 | 0.9556 | 662.3 | 2.397 | 4.766 |
| DBpedia | pgvector | 76 | 0.9449 | 7.0 | 141.873 | 211.159 |
| DBpedia | pgvectorfast | 74 | 0.9460 | 2,561.6 | 0.394 | 0.608 |
| DBpedia | Chroma | 119 | 0.9469 | 5.1 | 196.668 | 293.839 |
| DBpedia | Qdrant | 106 | 0.9431 | 1,130.4 | 1.338 | 3.032 |
