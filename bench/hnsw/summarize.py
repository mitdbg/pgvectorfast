#!/usr/bin/env python3
"""Export steady-state (Repeats 1-2) HNSW results and the two README charts."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import numpy as np

from hnsw_data import DATASETS, QUERY_SEED

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_style import PALETTE, apply_style, new_chart, add_legend, save_chart

STORES = ['pgvector', 'pgvectorfast', 'chroma', 'qdrant']
CHART_STORES = ['pgvector', 'chroma', 'qdrant', 'pgvectorfast']
NAMES = {'pgvector': 'pgvector', 'pgvectorfast': 'pgvectorfast',
         'chroma': 'Chroma', 'qdrant': 'Qdrant'}
COLORS = [PALETTE[i] for i in (0, 2, 3, 1)]
METRICS = ('qps', 'mean_ms', 'median_ms', 'p95_ms', 'p99_ms', 'recall_at_10')


def read_result(path, dataset, store, mode, paging=False):
    spec = DATASETS[dataset]
    r = json.loads(path.read_text())
    assert r['count'] == spec.count
    assert r.get('dimension', spec.dimensions) == spec.dimensions
    assert r.get('distance', spec.distance) == spec.distance
    assert r['query_order_seed'] == QUERY_SEED
    assert r['query_range'] == spec.timed_range(mode)
    calibration = r['calibration']
    assert calibration['query_order_seed'] == QUERY_SEED
    assert calibration['calibration_query_range'] == [0, spec.calibration_queries]
    assert calibration['target'] <= calibration['recall'] <= calibration['target'] + .005
    row = {'dataset': dataset, 'mode': mode, 'store': store,
           'ef_search': r['ef_search'], 'outcome': r['outcome']}
    if r['outcome'] != 'ok':
        assert store == 'chroma' and mode == 'oom' and not paging, r
        assert r.get('container_state', {}).get('OOMKilled'), r
        row['outcome'] = 'OOM killed at 2 GiB'
        return row

    repeats = r['repeats']
    assert len(repeats) == 3
    assert {x['queries'] for x in repeats} == {r['query_range'][1] - r['query_range'][0]}
    steady = repeats[1:]
    recalls = [x['recall_at_10'] for x in steady]
    assert max(recalls) - min(recalls) <= .001 + 1e-9, (
        f'repeat recall spread too large: {dataset} {store} {mode}: {recalls}')
    for stats in (r['memory_before'], r['memory_after']):
        assert int(stats['memory.max']) == (16 if mode == 'inmem' else 2) * 1024**3
        assert int(stats['memory.swap.max']) == (16 if paging else 0) * 1024**3
        if store == 'pgvectorfast':
            assert stats['calico_pool']['mode'] == 'calico'
            assert stats['calico_pool']['mapping_mismatches'] == 0
    if mode == 'oom':
        assert r['timed_read_bytes'] >= 64 * 1024**2
    if paging:
        assert int(r['memory_after']['memory.swap.current']) > 0

    row.update({field: statistics.mean(x[field] for x in steady) for field in METRICS})
    row['qps_min'] = min(x['qps'] for x in steady)
    row['qps_max'] = max(x['qps'] for x in steady)
    row['timed_read_bytes'] = r['timed_read_bytes']
    return row


def validate_recalls(rows):
    for dataset in {r['dataset'] for r in rows}:
        for mode in ('inmem', 'oom'):
            recalls = [r['recall_at_10'] for r in rows if r['dataset'] == dataset
                       and r['mode'] == mode and r['outcome'] == 'ok']
            assert max(recalls) - min(recalls) <= .01, f'recall mismatch: {dataset} {mode}: {recalls}'


def summarize(root, datasets):
    for dataset in datasets:
        spec = DATASETS[dataset]
        split = json.loads((root / f'{dataset}-query-split.json').read_text())
        calibration, inmem = split['calibration_indices'], split['inmem_indices']
        assert split['seed'] == QUERY_SEED
        assert len(calibration) == spec.calibration_queries
        assert len(inmem) == spec.queries - spec.calibration_queries
        assert set(calibration).isdisjoint(inmem)
        assert set(calibration + inmem) == set(range(spec.queries))
        assert split['warmup_indices'] == calibration[:spec.warmup_queries]
        assert split['oom_indices'] == inmem[:1000]

    rows = []
    for mode in ('inmem', 'oom'):
        for dataset in datasets:
            for store in STORES:
                path = root / f'{store}-{dataset}-{mode}.json'
                paged = root / 'chroma-paging' / f'chroma-{dataset}-paging.json'
                if store == 'chroma' and mode == 'oom' and not path.is_file() and paged.is_file():
                    rows.append(read_result(paged, dataset, store, mode, paging=True))
                else:
                    rows.append(read_result(path, dataset, store, mode))
    validate_recalls(rows)
    return rows


def chart_results(root, rows):
    """Use Chroma's paging measurements where available."""
    selected = []
    has_paging = False
    for row in rows:
        dataset, store, mode = row['dataset'], row['store'], row['mode']
        rerun_mode = 'inmem' if mode == 'inmem' else 'paging'
        path = root / 'chroma-paging' / f'chroma-{dataset}-{rerun_mode}.json'
        if store == 'chroma' and path.is_file():
            rerun = read_result(path, dataset, store, mode, paging=(mode == 'oom'))
            assert rerun['outcome'] == 'ok'
            assert rerun['ef_search'] == row['ef_search']
            selected.append(rerun)
            has_paging |= mode == 'oom'
        else:
            selected.append(row)
    validate_recalls(selected)
    return selected, has_paging


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--assets', type=Path, required=True)
    a = p.parse_args()
    datasets = [d for d in DATASETS if (a.results / f'{d}-query-split.json').is_file()]
    if not datasets:
        p.error('no dataset query splits found')
    rows = summarize(a.results, datasets)
    fields = ['dataset', 'mode', 'store', 'ef_search', 'outcome', 'recall_at_10',
              'qps', 'mean_ms', 'median_ms', 'p95_ms', 'p99_ms', 'qps_min', 'qps_max',
              'timed_read_bytes']
    with (a.results / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    lines = []
    for mode in ('inmem', 'oom'):
        lines += [f'## {mode}', '', '| Dataset | System | ef_search | Recall@10 | QPS | Mean (ms) | P95 (ms) |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
        for r in rows:
            if r['mode'] != mode:
                continue
            if r['outcome'] == 'ok':
                cells = [DATASETS[r['dataset']].label, NAMES[r['store']], str(r['ef_search']),
                    f"{r['recall_at_10']:.4f}", f"{r['qps']:,.1f}",
                    f"{r['mean_ms']:.3f}", f"{r['p95_ms']:.3f}"]
            else:
                cells = [DATASETS[r['dataset']].label, NAMES[r['store']], str(r['ef_search']),
                         '—', 'OOM at 2 GiB', '—', '—']
            lines += ['| ' + ' | '.join(cells) + ' |']
        lines += ['']
    (a.results / 'tables.md').write_text('\n'.join(lines))
    a.assets.mkdir(parents=True, exist_ok=True)
    plotted, has_paging = chart_results(a.results, rows)
    apply_style()
    for mode, title, budget in [('inmem', 'In-Memory HNSW', '16 GiB RAM'),
                                ('oom', 'Larger-Than-Memory HNSW', '2 GiB RAM')]:
        fig, ax = new_chart(title, budget)
        if len(datasets) >= 5:
            fig.set_size_inches(12.6, 6)
        xpos = np.arange(len(datasets))
        width = .20 if len(datasets) >= 5 else .19
        bar_scale = .84 if len(datasets) >= 5 else .92
        label_fs = 10.0 if len(datasets) >= 5 else 12
        use_log = (mode == 'oom')
        peak = max(r.get('qps_max', r.get('qps', 0)) if r['outcome'] == 'ok' else 0
                   for r in plotted if r['mode'] == mode)
        for j, store in enumerate(CHART_STORES):
            selected = [next(r for r in plotted if r['mode'] == mode
                        and r['dataset'] == ds and r['store'] == store) for ds in datasets]
            values = [r.get('qps', float('nan')) for r in selected]
            ranges = [[r['qps'] - r['qps_min'] if r['outcome'] == 'ok' else 0 for r in selected],
                      [r['qps_max'] - r['qps'] if r['outcome'] == 'ok' else 0 for r in selected]]
            xs = xpos + (j-1.5)*width
            bars = ax.bar(xs, values, width*bar_scale, label=NAMES[store], color=COLORS[j],
                          yerr=ranges, error_kw={'capsize': 3, 'elinewidth': 1}, zorder=3)
            for x, bar, r in zip(xs, bars, selected):
                if r['outcome'] == 'ok':
                    if mode == 'oom' and r['qps'] < 100:
                        label = f"{r['qps']:,.1f}"
                    else:
                        label = f"{r['qps']:,.0f}"
                    top = max(bar.get_height(), r['qps_max'])
                    if use_log:
                        ax.text(x, top * 1.15, label,
                                ha='center', va='bottom', fontsize=label_fs)
                    else:
                        ax.text(x, top + peak * .018, label,
                                ha='center', va='bottom', fontsize=label_fs)
                else:
                    ax.text(x, 2.2 if use_log else peak*.025, 'OOM', ha='center', va='bottom',
                            color=COLORS[j], weight='bold', fontsize=label_fs)
        if use_log:
            ax.set_yscale('log')
            ax.set_ylabel('QPS (mean of 2 warm repeats, log scale)')
            ax.set_ylim(1, peak * 2.2)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
                lambda v, _: f'{int(v):,}' if v >= 1 else ''))
        else:
            ax.set_ylabel('QPS (mean of 2 warm repeats)')
            ax.set_ylim(0, peak*1.18)
        ax.set_xticks(xpos, [DATASETS[dataset].label for dataset in datasets])
        add_legend(ax, 4)
        save_chart(fig, a.assets / f'hnsw_{mode}.png')


if __name__ == '__main__':
    main()
