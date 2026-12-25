"""Dataset sizes, distance metrics, and query splits for the HNSW benchmark."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Dataset:
    label: str
    count: int
    dimensions: int
    distance: str
    target: float
    queries: int = 10_000
    pg_type: str = 'vector'

    @property
    def calibration_queries(self):
        return self.queries * 2 // 5

    @property
    def warmup_queries(self):
        return self.calibration_queries // 2

    def timed_range(self, mode):
        start = self.calibration_queries
        return [start, self.queries if mode == 'inmem' else start + 1_000]


DATASETS = {
    'sift10m': Dataset('SIFT10M', 10_000_000, 128, 'l2', 0.9336),
    'deep10m': Dataset('DEEP10M', 10_000_000, 96, 'l2', 0.8712),
    'dpr1m': Dataset('DPR1M', 1_000_000, 768, 'ip', 0.95, queries=5_000),
    'cohere1m': Dataset('Cohere1M', 1_000_000, 1024, 'cosine', 0.95, queries=5_000),
    'dbpedia': Dataset('DBpedia', 975_000, 1536, 'cosine', 0.95, queries=5_000),
    'dbpedia3072': Dataset('DBpedia-3072', 975_000, 3072, 'cosine', 0.95, queries=5_000, pg_type='halfvec'),
}
QUERY_SEED = 20261115
