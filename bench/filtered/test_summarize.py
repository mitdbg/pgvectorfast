"""Check that filtered benchmarks compare the same query sequence."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class PairedQueriesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.timed = list(range(900))
        self.write("arxiv-fixture", {"count": 2138591})
        self.write("arxiv-split", {"calibration": [], "timed": self.timed})
        for store in ("pgvector", "pgvectorfast"):
            self.result(store, 16, self.timed)
            self.result(store, 2, self.timed[:300])

    def write(self, stem, value):
        (self.root / (stem + ".json")).write_text(json.dumps(value))

    def result(self, store, ram, indices):
        memory = {"memory.max": ram * 1024**3, "memory.swap.max": 16 * 1024**3,
                  "memory.events": "oom_kill 0",
                  "calico_pool": {"mode": "calico", "mapping_mismatches": 0}}
        metrics = {g: dict(queries=len(indices) // 3, recall_at_10=.95,
                           complete_fraction=1, qps=100, mean_ms=10, p50_ms=10, p95_ms=10)
                   for g in ("labels", "update_date_ts", "submitter")}
        metrics["all"] = dict(metrics["labels"], queries=len(indices))
        repeat = dict(queries=[{"query_index": i} for i in indices], metrics=metrics)
        self.write(f"{store}-arxiv-auto-{ram}g", dict(
            ram_gib=ram, swap_gib=16, server_cpu=2, client_cpu=0,
            timed_indices=indices, timed_read_bytes=64 * 1024**2,
            memory_before=memory, memory_after=memory, repeats=[repeat] * 3,
            configuration={"ef_search": 40, "max_scan_tuples": 20000}))

    def summarize(self):
        return subprocess.run(
            [sys.executable, str(Path(__file__).with_name("summarize.py")),
             "--results", str(self.root)], capture_output=True, text=True)

    def test_same_subset(self):
        result = self.summarize()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root / "comparison.csv").exists())

    def test_different_subset_or_order(self):
        for indices in (self.timed[300:600], self.timed[:300][::-1]):
            with self.subTest(first=indices[0]):
                self.result("pgvectorfast", 2, indices)
                result = self.summarize()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("arxiv 2 GiB: timed queries differ", result.stderr)
                self.assertFalse((self.root / "comparison.csv").exists())
