#!/usr/bin/env python3
"""
Full-dataset end-to-end PostgreSQL 18 + vectorfast HNSW distance-filter
evaluation with Direct I/O (io_method='io_uring', debug_io_direct='data')
and per-dataset memory sweeps (~15% OOM, ~35% OOM, and In-Memory).
"""

import argparse
import getpass
import json
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import h5py
import numpy as np
import psycopg

_DEFAULT_PG_BIN = "/tmp/pg-calico-work/install18/bin"
if not Path(_DEFAULT_PG_BIN).exists():
    _DEFAULT_PG_BIN = "/mnt/dbfork-xfs/backups/tmp-cleanup-2026-11-18-b9I0h0Uc/pg-calico-work/install18/bin"
PG_BIN = Path(os.environ.get("PG_BIN", _DEFAULT_PG_BIN))
BENCH_ROOT = Path("/mnt/dbfork-xfs/pgvector_bench")

MODES = [
    ("no_filter", False, "bitplane", None, False),
    ("bitplane", True, "bitplane", None, False),
    ("rabitq", True, "rabitq", None, False),
    ("rabitq_ssd", True, "rabitq_ssd", None, False),
    ("exrabitq_2b", True, "exrabitq_2b", None, False),
    ("exrabitq_4b", True, "exrabitq_4b", None, False),
    ("morphcache_df", True, "morphcache", 2, False),
    ("morphcache", True, "morphcache", 2, True),
    ("morphcache_t1", True, "morphcache", 1, False),
    ("morphcache_t2", True, "morphcache", 2, False),
    ("morphcache_t3", True, "morphcache", 3, False),
    ("morphcache_t4", True, "morphcache", 4, False),
]

# Memory sweeps expressed as fractions of the built HNSW index size:
#   oom_tight (~15% index), oom_mid (~35% index), inmem (~130% index)
DEFAULT_SWEEP_RATIOS = [
    ("oom_15pct", 0.15),
    ("oom_25pct", 0.25),
    ("oom_35pct", 0.35),
    ("inmem",     1.30),
]

QUERY_COUNTS = {
    "nytimes-256":        (400, 400),
    "fashion-mnist-784":  (400, 400),
    "mnist-784":          (400, 400),
    "clustered-rag-1024": (300, 300),
    "dbpedia-1536":       (250, 250),
    "dbpedia-3072":       (250, 250),
}


def load_dataset(name, n_queries):
    rng = np.random.default_rng(20261120)
    if name in ("nytimes-256", "fashion-mnist-784", "mnist-784"):
        fname = {
            "nytimes-256": "nytimes-256-angular.hdf5",
            "fashion-mnist-784": "fashion-mnist-784-euclidean.hdf5",
            "mnist-784": "mnist-784-euclidean.hdf5",
        }[name]
        metric = "cosine" if name == "nytimes-256" else "l2"
        with h5py.File(BENCH_ROOT / fname, "r") as f:
            train = np.array(f["train"], dtype=np.float32)
            test = np.array(f["test"][:n_queries], dtype=np.float32)
            gt = np.array(f["neighbors"][:n_queries, :10], dtype=np.int64) + 1
        return train, test, gt, metric, "vector"

    if name == "clustered-rag-1024":
        n_base, dim, n_clusters, subspace_dim = 200000, 1024, 20, 24
        basis, _ = np.linalg.qr(rng.standard_normal((dim, subspace_dim)).astype(np.float32))
        centers_low = rng.standard_normal((n_clusters, subspace_dim)).astype(np.float32) * 3.0
        centers = centers_low @ basis.T
        cid = rng.integers(0, n_clusters, size=n_base)
        train = centers[cid] + rng.standard_normal((n_base, dim)).astype(np.float32) * 0.08
        train /= np.linalg.norm(train, axis=1, keepdims=True)
        qid = rng.integers(0, n_clusters, size=n_queries)
        test = centers[qid] + rng.standard_normal((n_queries, dim)).astype(np.float32) * 0.08
        test /= np.linalg.norm(test, axis=1, keepdims=True)
        gt = np.empty((n_queries, 10), dtype=np.int64)
        for i in range(0, n_queries, 100):
            qb = test[i : i + 100]
            sims = qb @ train.T
            idx = np.argpartition(-sims, 10, axis=1)[:, :10]
            row_s = np.take_along_axis(-sims, idx, axis=1)
            order = np.argsort(row_s, axis=1)
            gt[i : i + len(qb)] = np.take_along_axis(idx, order, axis=1) + 1
        return train, test, gt, "cosine", "vector"

    if name in ("dbpedia-1536", "dbpedia-3072"):
        sub = "dbpedia_3072_1M_data" if name == "dbpedia-3072" else "dbpedia_openai_1M_data"
        pg_type = "halfvec" if name == "dbpedia-3072" else "vector"
        train = np.load(BENCH_ROOT / sub / "vectors.npy", mmap_mode="r")
        test_list, gt_list = [], []
        with (BENCH_ROOT / sub / "tests.jsonl").open("r") as f:
            for idx_line, line in enumerate(f):
                if idx_line >= n_queries:
                    break
                rec = json.loads(line)
                test_list.append(rec["query"])
                gt_list.append(rec["closest_ids"][:10])
        test = np.asarray(test_list, dtype=np.float32)
        gt = np.asarray(gt_list, dtype=np.int64) + 1
        return train, test, gt, "cosine", pg_type

    raise ValueError(f"Unknown dataset {name}")


def vec_to_str(vec):
    return "[" + ",".join(f"{float(x):.6g}" for x in vec) + "]"


def write_conf(data_dir, socket_dir, port, shared_buffers, cache_mb, build_workers, direct_io):
    conf = data_dir / "postgresql.conf"
    # Rewrite from postgresql.conf.base so repeated restarts stay clean
    base_conf = data_dir / "postgresql.conf.base"
    if not base_conf.exists():
        shutil.copy2(conf, base_conf)
    shutil.copy2(base_conf, conf)
    with conf.open("a") as f:
        f.write(
            f"\nlisten_addresses=''\n"
            f"unix_socket_directories='{socket_dir}'\n"
            f"port={port}\n"
            f"shared_buffers='{shared_buffers}'\n"
            f"shared_preload_libraries='vectorfast'\n"
            f"hnsw.morph_cache_size={cache_mb}\n"
            f"autovacuum=off\njit=off\n"
            f"max_worker_processes={max(8, build_workers)}\n"
            f"max_parallel_maintenance_workers={build_workers}\n"
            f"maintenance_work_mem='8GB'\n"
        )
        if direct_io:
            f.write("io_method='io_uring'\ndebug_io_direct='data'\n")


def start_pg(data_dir, socket_dir, port, shared_buffers, cache_mb, build_workers=16, direct_io=True, pin_cpus=None):
    write_conf(data_dir, socket_dir, port, shared_buffers, cache_mb, build_workers, direct_io)
    cmd = [str(PG_BIN / "pg_ctl"), "-D", str(data_dir), "-l", str(data_dir.parent / (data_dir.name + ".log")), "-w", "start"]
    if pin_cpus:
        cmd = ["taskset", "-c", pin_cpus] + cmd
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def stop_pg(data_dir):
    if data_dir.exists():
        subprocess.run([str(PG_BIN / "pg_ctl"), "-D", str(data_dir), "-m", "fast", "-w", "stop"],
                       check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def copy_binary_batches(conn, table, train, pg_type, batch_size=2000):
    n_base, dim = train.shape
    elem_size = 2 if pg_type == "halfvec" else 4
    be_dtype = ">f2" if pg_type == "halfvec" else ">f4"
    vec_len = 4 + dim * elem_size
    vec_hdr = struct.pack(">IHH", vec_len, dim, 0)
    col_hdr = struct.pack(">HI", 2, 8)  # 2 cols, col0 len=8

    with conn.cursor().copy(f"COPY {table} (id, emb) FROM STDIN (FORMAT BINARY)") as cp:
        cp.write(b"PGCOPY\n\xff\r\n\x00\x00\x00\x00\x00\x00\x00\x00\x00")
        for start in range(0, n_base, batch_size):
            end = min(start + batch_size, n_base)
            chunk = np.asarray(train[start:end], dtype=be_dtype)
            buf = bytearray()
            for idx in range(end - start):
                row_id = start + idx + 1
                buf += col_hdr
                buf += struct.pack(">q", row_id)
                buf += vec_hdr
                buf += chunk[idx].tobytes()
            cp.write(bytes(buf))
        cp.write(struct.pack(">h", -1))


def run_dataset_bench(dataset, work_root, port, ef_search, build_workers, sweep_ratios, selected_modes=None, repeats=4, cache_ratio=0.25, pin_pg_cpu=None, pin_client_cpu=None, pin_build_cpus=None):
    n_warmup, n_timed = QUERY_COUNTS[dataset]
    train, test, gt, metric, pg_type = load_dataset(dataset, n_warmup + n_timed)
    n_base, dim = train.shape
    op = "<->" if metric == "l2" else "<=>"
    ops_cls = f"{pg_type}_{metric}_ops"
    table = "items"

    data_dir = work_root / dataset.replace("-", "_")
    socket_dir = work_root / (dataset.replace("-", "_") + "-sock")
    if data_dir.exists():
        stop_pg(data_dir)
        shutil.rmtree(data_dir)
    if socket_dir.exists():
        shutil.rmtree(socket_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    socket_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [str(PG_BIN / "initdb"), "-D", str(data_dir), "--no-locale", "-E", "UTF8", "--auth=trust"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

    results = []
    try:
        # Phase 1: Build table & HNSW index once with large build memory (no direct I/O needed for build)
        start_pg(data_dir, socket_dir, port, "4GB", 0, build_workers=build_workers, direct_io=False, pin_cpus=pin_build_cpus)
        with psycopg.connect(host=str(socket_dir), port=port, user=getpass.getuser(),
                             dbname="postgres", autocommit=True) as conn:
            conn.execute("CREATE EXTENSION vectorfast")
            conn.execute(f"CREATE TABLE {table} (id bigint PRIMARY KEY, emb {pg_type}({dim}))")

            t0 = time.perf_counter()
            copy_binary_batches(conn, table, train, pg_type)
            load_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            conn.execute(f"CREATE INDEX {table}_hnsw_idx ON {table} USING hnsw (emb {ops_cls}) WITH (m=16, ef_construction=64)")
            conn.execute(f"VACUUM (FREEZE, ANALYZE) {table}")
            conn.execute("CHECKPOINT")
            build_s = time.perf_counter() - t1

            table_bytes, index_bytes = conn.execute(
                f"SELECT pg_total_relation_size('{table}'), pg_relation_size('{table}_hnsw_idx')"
            ).fetchone()
            table_mb = round(table_bytes / (1024 * 1024), 1)
            index_mb = round(index_bytes / (1024 * 1024), 1)
            print(f"\n[{dataset}] dim={dim} {pg_type} {metric} N={n_base:,} | table={table_mb}MB index={index_mb}MB | load={load_s:.1f}s build={build_s:.1f}s", flush=True)
        stop_pg(data_dir)

        warmup_q = [vec_to_str(q) for q in test[:n_warmup]]
        timed_q = [vec_to_str(q) for q in test[n_warmup : n_warmup + n_timed]]
        timed_gt = gt[n_warmup : n_warmup + n_timed]
        sql = f"SELECT id FROM {table} ORDER BY emb {op} %s::{pg_type}({dim}) LIMIT 10"

        if pin_client_cpu is not None:
            os.sched_setaffinity(0, {pin_client_cpu})
        pg_pin_str = str(pin_pg_cpu) if pin_pg_cpu is not None else None

        # Phase 2: Sweep memory configurations proportionally to actual index_mb with Direct I/O
        for sweep_label, ratio in sweep_ratios:
            sb_mb = max(16, int(round(index_mb * ratio)))
            df_mb = max(8, int(round(sb_mb * cache_ratio)))
            pin_note = f" pin_pg=cpu{pin_pg_cpu} pin_cli=cpu{pin_client_cpu}" if pin_pg_cpu is not None else ""
            print(f"  -- Sweep {sweep_label} ({ratio*100:.0f}% of {index_mb}MB idx): shared_buffers={sb_mb}MB dist_filter_cache={df_mb}MB (Direct I/O{pin_note}) --", flush=True)
            start_pg(data_dir, socket_dir, port, f"{sb_mb}MB", df_mb, build_workers=4, direct_io=True, pin_cpus=pg_pin_str)
            try:
                with psycopg.connect(host=str(socket_dir), port=port, user=getpass.getuser(),
                                     dbname="postgres", autocommit=True) as aconn:
                    if aconn.execute("SELECT calico.status()").fetchone()[0] != "calico":
                        aconn.execute("CALL calico.activate(30000)")
                    assert aconn.execute("SELECT calico.status()").fetchone()[0] == "calico"
                for mode_label, enable_df, df_mode, sp_tiers, enable_rb in MODES:
                    if selected_modes is not None and mode_label not in selected_modes:
                        continue
                    with psycopg.connect(host=str(socket_dir), port=port, user=getpass.getuser(),
                                         dbname="postgres", autocommit=True) as mconn:
                        if pin_pg_cpu is not None:
                            bpid = mconn.execute("SELECT pg_backend_pid()").fetchone()[0]
                            os.sched_setaffinity(bpid, {pin_pg_cpu})
                        mconn.execute("SET enable_seqscan = off")
                        mconn.execute(f"SET hnsw.ef_search = {ef_search}")
                        mconn.execute(f"SET hnsw.enable_dist_filter = {'on' if enable_df else 'off'}")
                        mconn.execute(f"SET hnsw.enable_morphcache = {'on' if enable_rb else 'off'}")
                        mconn.execute(f"SET hnsw.dist_filter_mode = '{df_mode}'")
                        if sp_tiers is not None:
                            mconn.execute(f"SET hnsw.morphcache_max_tiers = {sp_tiers}")

                        for qv in warmup_q:
                            mconn.execute(sql, (qv,)).fetchall()

                        lat_ms = []
                        total_hits = 0
                        total_elapsed = 0.0
                        total_queries = 0
                        st_before = None
                        io_before = None
                        pgio_before = None
                        for rep in range(1, repeats + 1):
                            if rep == 2 or repeats == 1:
                                if st_before is None:
                                    st_before = json.loads(mconn.execute("SELECT calico.pool_statistics()::text").fetchone()[0])
                                    io_before = mconn.execute(
                                        "SELECT COALESCE(idx_blks_read, 0), COALESCE(idx_blks_hit, 0) "
                                        "FROM pg_statio_user_indexes WHERE indexrelname = %s",
                                        (f"{table}_hnsw_idx",),
                                    ).fetchone()
                                    pgio_before = mconn.execute(
                                        "SELECT COALESCE(SUM(reads), 0) FROM pg_stat_io "
                                        "WHERE backend_type = 'client backend' AND object = 'relation' AND context = 'normal'"
                                    ).fetchone()[0]

                            rep_hits = 0
                            t_start = time.perf_counter()
                            for qi, qv in enumerate(timed_q):
                                qs = time.perf_counter()
                                rows = mconn.execute(sql, (qv,)).fetchall()
                                if rep >= 2 or repeats == 1:
                                    lat_ms.append((time.perf_counter() - qs) * 1000.0)
                                got = {r[0] for r in rows}
                                rep_hits += len(got & set(timed_gt[qi].tolist()))
                            rep_elapsed = time.perf_counter() - t_start
                            if rep == 1 and repeats > 1:
                                continue
                            total_hits += rep_hits
                            total_elapsed += rep_elapsed
                            total_queries += len(timed_q)

                        st_after = json.loads(mconn.execute("SELECT calico.pool_statistics()::text").fetchone()[0])
                        io_after = mconn.execute(
                            "SELECT COALESCE(idx_blks_read, 0), COALESCE(idx_blks_hit, 0) "
                            "FROM pg_statio_user_indexes WHERE indexrelname = %s",
                            (f"{table}_hnsw_idx",),
                        ).fetchone()
                        pgio_after = mconn.execute(
                            "SELECT COALESCE(SUM(reads), 0) FROM pg_stat_io "
                            "WHERE backend_type = 'client backend' AND object = 'relation' AND context = 'normal'"
                        ).fetchone()[0]

                        df_b = st_after.get("dist_filter", {})
                        df_a = st_before.get("dist_filter", {})
                        cands = df_b.get("candidates", 0) - df_a.get("candidates", 0)
                        chits = df_b.get("cache_hits", 0) - df_a.get("cache_hits", 0)
                        pb3 = df_b.get("pruned_b3", 0) - df_a.get("pruned_b3", 0)
                        pb2 = df_b.get("pruned_b2", 0) - df_a.get("pruned_b2", 0)
                        plo2 = df_b.get("pruned_lo2", 0) - df_a.get("pruned_lo2", 0)
                        fver = df_b.get("full_verified", 0) - df_a.get("full_verified", 0)
                        pruned = pb3 + pb2 + plo2
                        prune_of_hits = (100.0 * pruned / chits) if chits > 0 else 0.0

                        rb_b = st_after.get("morphcache", {})
                        rb_a = st_before.get("morphcache", {})
                        rb_cprobes = rb_b.get("code_probes", 0) - rb_a.get("code_probes", 0)
                        rb_chits = rb_b.get("code_hits", 0) - rb_a.get("code_hits", 0)
                        rb_aprobes = rb_b.get("adj_probes", 0) - rb_a.get("adj_probes", 0)
                        rb_ahits = rb_b.get("adj_hits", 0) - rb_a.get("adj_hits", 0)
                        rb_tmiss = rb_b.get("trav_misses", 0) - rb_a.get("trav_misses", 0)
                        rb_pver = rb_b.get("pivot_verified", 0) - rb_a.get("pivot_verified", 0)
                        rb_rver = rb_b.get("rerank_verified", 0) - rb_a.get("rerank_verified", 0)
                        rb_l2ev = rb_b.get("l2_evals", 0) - rb_a.get("l2_evals", 0)
                        rb_l2pr = rb_b.get("l2_promotions", 0) - rb_a.get("l2_promotions", 0)
                        rb_subev = rb_b.get("subbit_evals", 0) - rb_a.get("subbit_evals", 0)
                        rb_tpr = rb_b.get("tier_promotions", 0) - rb_a.get("tier_promotions", 0)
                        rb_resc = rb_b.get("rescues", 0) - rb_a.get("rescues", 0)
                        rb_demo = rb_b.get("demotions", 0) - rb_a.get("demotions", 0)
                        rb_devict = rb_b.get("dir_evictions", 0) - rb_a.get("dir_evictions", 0)
                        rb_zre = rb_b.get("zero_reencode_reuses", 0) - rb_a.get("zero_reencode_reuses", 0)
                        rb_target_tier = rb_b.get("target_tier", -1)
                        rb_max_feasible_tier = rb_b.get("max_feasible_tier", rb_target_tier)
                        rb_avg_adj_bytes = rb_b.get("avg_adj_bytes", 0)
                        rb_ewma_adj_hit_pct = rb_b.get("ewma_adj_hit_pct", 0.0)

                        idx_reads = (io_after[0] - io_before[0]) if (io_after and io_before) else 0
                        idx_hits = (io_after[1] - io_before[1]) if (io_after and io_before) else 0
                        pgio_reads = int(pgio_after - pgio_before) if (pgio_after is not None and pgio_before is not None) else 0
                        io_per_q = round(pgio_reads / max(1, total_queries), 1)

                        qps = total_queries / total_elapsed
                        recall = total_hits / (total_queries * 10.0)
                        p50 = float(np.percentile(lat_ms, 50))
                        p95 = float(np.percentile(lat_ms, 95))

                        row = {
                            "dataset": dataset,
                            "n_base": n_base,
                            "dim": dim,
                            "metric": metric,
                            "pg_type": pg_type,
                            "table_mb": table_mb,
                            "index_mb": index_mb,
                            "sweep": sweep_label,
                            "sb_mb": sb_mb,
                            "cache_mb": df_mb,
                            "mode": mode_label,
                            "qps": round(qps, 2),
                            "p50_ms": round(p50, 3),
                            "p95_ms": round(p95, 3),
                            "recall_at_10": round(recall, 4),
                            "candidates": cands,
                            "cache_hits": chits,
                            "pruned": pruned,
                            "pruned_t1": pb3,
                            "pruned_t2": pb2,
                            "pruned_t34": plo2,
                            "full_verified": fver,
                            "prune_of_hits_pct": round(prune_of_hits, 2),
                            "idx_blks_read": idx_reads,
                            "idx_blks_hit": idx_hits,
                            "pg_stat_io_reads": pgio_reads,
                            "io_reads_per_q": io_per_q,
                            "rb_code_hit_pct": round(100.0 * rb_chits / rb_cprobes, 2) if rb_cprobes > 0 else 0.0,
                            "rb_adj_hit_pct": round(100.0 * rb_ahits / rb_aprobes, 2) if rb_aprobes > 0 else 0.0,
                            "rb_trav_misses": rb_tmiss,
                            "rb_pivot_verified": rb_pver,
                            "rb_rerank_verified": rb_rver,
                            "rb_l2_evals": rb_l2ev,
                            "rb_l2_promotions": rb_l2pr,
                            "rb_subbit_evals": rb_subev,
                            "rb_subbit_pct": round(100.0 * rb_subev / rb_chits, 2) if rb_chits > 0 else 0.0,
                            "rb_tier_promotions": rb_tpr,
                            "rb_rescues": rb_resc,
                            "rb_demotions": rb_demo,
                            "rb_dir_evictions": rb_devict,
                            "rb_zero_reencode_reuses": rb_zre,
                            "rb_target_tier": rb_target_tier,
                            "rb_max_feasible_tier": rb_max_feasible_tier,
                            "rb_avg_adj_bytes": rb_avg_adj_bytes,
                            "rb_ewma_adj_hit_pct": rb_ewma_adj_hit_pct,
                        }
                        results.append(row)
                        if enable_rb:
                            ch_pct = row["rb_code_hit_pct"]
                            ah_pct = row["rb_adj_hit_pct"]
                            sb_pct = row["rb_subbit_pct"]
                            tot_ver = rb_tmiss + rb_pver + rb_rver
                            print(
                                f"    {mode_label:15s} | QPS={qps:7.1f} p50={p50:6.2f}ms p95={p95:6.2f}ms "
                                f"R@10={recall:.4f} | ch={ch_pct:5.1f}% ah={ah_pct:5.1f}% sub={sb_pct:4.1f}% "
                                f"ver={tot_ver:7d} io/q={io_per_q:5.1f} t={rb_target_tier}/{rb_max_feasible_tier} zr={rb_zre}",
                                flush=True,
                            )
                        else:
                            print(
                                f"    {mode_label:15s} | QPS={qps:7.1f} p50={p50:6.2f}ms p95={p95:6.2f}ms "
                                f"R@10={recall:.4f} | prune={prune_of_hits:5.1f}% ver={fver:7d} "
                                f"io/q={io_per_q:5.1f}",
                                flush=True,
                            )
            finally:
                stop_pg(data_dir)
    finally:
        if pin_client_cpu is not None:
            os.sched_setaffinity(0, set(range(os.cpu_count() or 32)))
        stop_pg(data_dir)
        if data_dir.exists():
            shutil.rmtree(data_dir)
        if socket_dir.exists():
            shutil.rmtree(socket_dir)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=[
        "fashion-mnist-784",
        "mnist-784",
        "nytimes-256",
        "clustered-rag-1024",
        "dbpedia-1536",
        "dbpedia-3072",
    ])
    p.add_argument("--ef-search", type=int, default=96)
    p.add_argument("--build-workers", type=int, default=16)
    p.add_argument("--port", type=int, default=55499)
    p.add_argument("--work-root", type=Path, default=Path("/tmp/pgvf_df_bench"))
    p.add_argument("--modes", nargs="+", default=None)
    p.add_argument("--sweeps", nargs="+", default=None)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--cache-ratio", type=float, default=0.25)
    p.add_argument("--pin-pg-cpu", type=int, default=8)
    p.add_argument("--pin-client-cpu", type=int, default=4)
    p.add_argument("--pin-build-cpus", type=str, default="16-23")
    p.add_argument("--out", type=Path, default=Path("bench/hnsw/results/dist_filter_modes_full_sweep.json"))
    args = p.parse_args()

    sweep_ratios = DEFAULT_SWEEP_RATIOS
    if args.sweeps is not None:
        sweep_ratios = [s for s in DEFAULT_SWEEP_RATIOS if s[0] in args.sweeps]
    selected_modes = set(args.modes) if args.modes is not None else None

    args.work_root.mkdir(parents=True, exist_ok=True)
    all_results = []
    for ds in args.datasets:
        res = run_dataset_bench(
            ds, args.work_root, args.port, args.ef_search, args.build_workers,
            sweep_ratios, selected_modes, repeats=args.repeats, cache_ratio=args.cache_ratio,
            pin_pg_cpu=args.pin_pg_cpu, pin_client_cpu=args.pin_client_cpu,
            pin_build_cpus=args.pin_build_cpus,
        )
        all_results.extend(res)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(all_results, indent=2))
    print(f"Saved {len(all_results)} rows to {args.out}", flush=True)


if __name__ == "__main__":
    main()
