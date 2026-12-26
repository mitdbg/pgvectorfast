(function () {
  'use strict';

  const STORE_ORDER = ['pgvector', 'chroma', 'qdrant', 'pgvectorfast'];
  const STORE_LABELS = {
    pgvector: 'pgvector',
    chroma: 'Chroma',
    qdrant: 'Qdrant',
    pgvectorfast: 'pgvectorfast',
  };
  const STORE_COLORS = {
    pgvector: '#4c78a8',
    chroma: '#b279a2',
    qdrant: '#54a24b',
    pgvectorfast: '#f58518',
  };
  const OLAP_COLORS = ['#f58518', '#4c78a8', '#54a24b', '#b279a2', '#e45756'];

  let DATA = null;
  let state = {
    bench: 'hnsw_inmem',
    view: 'chart',
    scale: 'linear',
    calicoMode: 'calico',
  };

  const tooltip = document.getElementById('chart-tooltip');

  function fmtNum(v, decimals = 0) {
    return Number(v).toLocaleString('en-US', {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
  }

  function showTooltip(evt, title, swatchColor, rows) {
    const htmlRows = rows
      .map(([k, v]) => `<div class="tt-k">${k}</div><div class="tt-v">${v}</div>`)
      .join('');
    tooltip.innerHTML =
      `<div class="tt-title"><span class="tt-swatch" style="background:${swatchColor}"></span>${title}</div>` +
      `<div class="tt-grid">${htmlRows}</div>`;
    tooltip.classList.add('visible');
    moveTooltip(evt);
  }

  function moveTooltip(evt) {
    const pad = 14;
    const rect = tooltip.getBoundingClientRect();
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + rect.width > window.innerWidth - 10) x = evt.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 10) y = evt.clientY - rect.height - pad;
    tooltip.style.left = Math.max(8, x) + 'px';
    tooltip.style.top = Math.max(8, y) + 'px';
  }

  function hideTooltip() {
    tooltip.classList.remove('visible');
  }

  /* Theme toggle */
  function initTheme() {
    const btn = document.getElementById('theme-toggle');
    const lbl = document.getElementById('theme-label');
    function syncLabel() {
      const dark = document.documentElement.getAttribute('data-theme') === 'dark';
      lbl.textContent = dark ? 'Light' : 'Dark';
    }
    syncLabel();
    btn.addEventListener('click', () => {
      const dark = document.documentElement.getAttribute('data-theme') === 'dark';
      const next = dark ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      localStorage.setItem('pgvf-theme', next);
      syncLabel();
      renderBench();
    });
  }

  /* Copy buttons */
  function initCopy() {
    document.querySelectorAll('[data-copy], [data-copy-target]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const text = btn.dataset.copy || document.getElementById(btn.dataset.copyTarget).textContent;
        try {
          await navigator.clipboard.writeText(text.trim());
          const orig = btn.textContent;
          btn.textContent = 'Copied!';
          setTimeout(() => { btn.textContent = orig; }, 1400);
        } catch (_) {}
      });
    });
  }

  /* Install tabs */
  function initInstallTabs() {
    const tabs = document.querySelectorAll('#install-tabs .tab-btn');
    const panes = document.querySelectorAll('.install-pane');
    tabs.forEach((btn) => {
      btn.addEventListener('click', () => {
        const target = btn.dataset.install;
        tabs.forEach((b) => b.classList.toggle('active', b === btn));
        panes.forEach((p) => p.classList.toggle('active', p.dataset.pane === target));
      });
    });
  }

  /* Populate hero KPIs from live benchmarks.json */
  function syncHeroKpis() {
    if (!DATA) return;
    const s = DATA.summary;
    document.getElementById('nav-version').textContent = 'v' + DATA.version;
    document.getElementById('kpi-inmem').textContent = `${s.inmem_min_vs_pgvector}×–${s.inmem_max_vs_pgvector}×`;
    document.getElementById('kpi-inmem-sub').textContent =
      `vs. pgvector across 5 datasets (up to ${s.inmem_max_vs_qdrant}× vs. Qdrant)`;
    document.getElementById('kpi-oom').textContent = `up to ${Math.round(s.oom_max_vs_pgvector)}×`;
    document.getElementById('kpi-oom-sub').textContent =
      `vs. pgvector (${s.oom_max_dataset}) at Recall@10 ≈ 0.95`;
    document.getElementById('kpi-filtered').textContent =
      `${s.filtered_16g_speedup.toFixed(1)}× / ${s.filtered_2g_speedup.toFixed(1)}×`;
    document.getElementById('kpi-olap').textContent = `up to ${s.olap_max_speedup.toFixed(1)}×`;
  }

  /* Interactive Benchmark Explorer */
  function initBenchControls() {
    document.querySelectorAll('#bench-tabs .tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.bench = btn.dataset.bench;
        state.scale = state.bench === 'hnsw_oom' ? 'log' : 'linear';
        syncBenchButtons();
        renderBench();
      });
    });

    document.querySelectorAll('[data-view]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.view = btn.dataset.view;
        syncBenchButtons();
        renderBench();
      });
    });

    document.querySelectorAll('[data-scale]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.scale = btn.dataset.scale;
        syncBenchButtons();
        renderBench();
      });
    });
  }

  function syncBenchButtons() {
    document.querySelectorAll('#bench-tabs .tab-btn').forEach((b) =>
      b.classList.toggle('active', b.dataset.bench === state.bench));
    document.querySelectorAll('[data-view]').forEach((b) =>
      b.classList.toggle('active', b.dataset.view === state.view));
    document.querySelectorAll('[data-scale]').forEach((b) =>
      b.classList.toggle('active', b.dataset.scale === state.scale));
    const showScale = state.view === 'chart' &&
      (state.bench === 'hnsw_inmem' || state.bench === 'hnsw_oom' ||
       state.bench === 'filtered_16g' || state.bench === 'filtered_2g');
    document.getElementById('scale-toggle-wrap').style.display = showScale ? 'inline-flex' : 'none';
  }

  function svgColors() {
    const cs = getComputedStyle(document.documentElement);
    return {
      text: cs.getPropertyValue('--text').trim(),
      muted: cs.getPropertyValue('--text-muted').trim(),
      grid: cs.getPropertyValue('--border').trim(),
      axis: cs.getPropertyValue('--border-strong').trim(),
    };
  }

  function renderBench() {
    if (!DATA) return;
    const chartEl = document.getElementById('bench-chart-container');
    const tableEl = document.getElementById('bench-table-container');
    const legendEl = document.getElementById('bench-legend');
    const hlEl = document.getElementById('bench-highlights');
    const footEl = document.getElementById('bench-footnote');
    const pngLink = document.getElementById('bench-png-link');

    chartEl.style.display = state.view === 'chart' ? 'block' : 'none';
    tableEl.style.display = state.view === 'table' ? 'block' : 'none';

    const pngMap = {
      hnsw_inmem: 'assets/hnsw_inmem.png',
      hnsw_oom: 'assets/hnsw_oom.png',
      filtered_16g: 'assets/filtered_arxiv_16g.png',
      filtered_2g: 'assets/filtered_arxiv_2g.png',
      ivfflat: 'assets/ivfflat_latency.png',
      olap: 'assets/olap_speedup.png',
    };
    pngLink.href = pngMap[state.bench];

    if (state.bench === 'hnsw_inmem' || state.bench === 'hnsw_oom') {
      renderHnswBench(state.bench === 'hnsw_inmem' ? 'inmem' : 'oom', chartEl, tableEl, legendEl, hlEl, footEl);
    } else if (state.bench === 'filtered_16g' || state.bench === 'filtered_2g') {
      renderFilteredBench(state.bench === 'filtered_16g' ? 16 : 2, chartEl, tableEl, legendEl, hlEl, footEl);
    } else if (state.bench === 'ivfflat') {
      renderIvfflatBench(chartEl, tableEl, legendEl, hlEl, footEl);
    } else {
      renderOlapBench(chartEl, tableEl, legendEl, hlEl, footEl);
    }
  }

  function renderHnswBench(mode, chartEl, tableEl, legendEl, hlEl, footEl) {
    const datasets = DATA.hnsw.datasets;
    const rows = DATA.hnsw[mode];
    const c = svgColors();
    const isLog = state.scale === 'log';

    const W = 980, H = 365;
    const pad = { top: 32, right: 20, bottom: 50, left: 70 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const maxVal = Math.max(...rows.map((r) => Math.max(r.qps, r.qps_max)));
    const yMin = isLog ? 1 : 0;
    const yMax = isLog ? Math.pow(10, Math.ceil(Math.log10(maxVal * 1.6))) : maxVal * 1.18;

    function yPos(val) {
      if (isLog) {
        const clamped = Math.max(yMin, val);
        const frac = (Math.log10(clamped) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin));
        return pad.top + plotH * (1 - frac);
      }
      return pad.top + plotH * (1 - val / yMax);
    }

    const ticks = [];
    if (isLog) {
      for (let e = 0; Math.pow(10, e) <= yMax * 1.01; e++) ticks.push(Math.pow(10, e));
    } else {
      const step = maxVal > 3000 ? 1000 : (maxVal > 1000 ? 500 : 200);
      for (let v = 0; v <= yMax; v += step) ticks.push(v);
    }

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="HNSW ${mode} throughput chart">`;
    ticks.forEach((t) => {
      const y = yPos(t);
      svg += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="${c.grid}" stroke-width="1"/>`;
      svg += `<text x="${pad.left - 10}" y="${y + 4}" text-anchor="end" font-size="11.5" fill="${c.muted}" font-family="var(--font-mono)">${fmtNum(t)}</text>`;
    });
    svg += `<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="${c.axis}" stroke-width="1.2"/>`;
    svg += `<line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="${c.axis}" stroke-width="1.2"/>`;
    svg += `<text transform="rotate(-90)" x="${-(pad.top + plotH / 2)}" y="18" text-anchor="middle" font-size="12" font-weight="600" fill="${c.muted}">QPS (${isLog ? 'log scale' : 'higher is better'})</text>`;

    const groupW = plotW / datasets.length;
    const barW = Math.min(34, (groupW * 0.78) / STORE_ORDER.length);
    const barGap = 4;
    const clusterW = STORE_ORDER.length * barW + (STORE_ORDER.length - 1) * barGap;

    const barMeta = [];
    datasets.forEach((ds, di) => {
      const cx = pad.left + (di + 0.5) * groupW;
      svg += `<text x="${cx}" y="${pad.top + plotH + 22}" text-anchor="middle" font-size="13" font-weight="700" fill="${c.text}">${ds.label}</text>`;
      svg += `<text x="${cx}" y="${pad.top + plotH + 38}" text-anchor="middle" font-size="10.5" fill="${c.muted}">${ds.dimensions}D · ${ds.distance.toUpperCase()}</text>`;

      const pgvRow = rows.find((r) => r.dataset === ds.id && r.store === 'pgvector');

      STORE_ORDER.forEach((st, si) => {
        const r = rows.find((x) => x.dataset === ds.id && x.store === st);
        if (!r) return;
        const x = cx - clusterW / 2 + si * (barW + barGap);
        const y = yPos(r.qps);
        const bh = Math.max(2, pad.top + plotH - y);
        const color = STORE_COLORS[st];
        const idx = barMeta.length;
        barMeta.push({ r, ds, pgvRow, color });

        svg += `<rect class="svg-bar" data-idx="${idx}" x="${x}" y="${y}" width="${barW}" height="${bh}" rx="3" fill="${color}" style="cursor:pointer;transition:opacity .12s"/>`;

        const yLo = yPos(r.qps_min);
        const yHi = yPos(r.qps_max);
        const mx = x + barW / 2;
        svg += `<line x1="${mx}" y1="${yHi}" x2="${mx}" y2="${yLo}" stroke="${c.text}" stroke-width="1.2" opacity="0.72" pointer-events="none"/>`;
        svg += `<line x1="${mx - 4}" y1="${yHi}" x2="${mx + 4}" y2="${yHi}" stroke="${c.text}" stroke-width="1.2" opacity="0.72" pointer-events="none"/>`;
        svg += `<line x1="${mx - 4}" y1="${yLo}" x2="${mx + 4}" y2="${yLo}" stroke="${c.text}" stroke-width="1.2" opacity="0.72" pointer-events="none"/>`;

        const labelTop = Math.min(y, yHi) - 6;
        const lbl = (mode === 'oom' && r.qps < 100) ? fmtNum(r.qps, 1) : fmtNum(Math.round(r.qps), 0);
        svg += `<text x="${mx}" y="${Math.max(pad.top - 4, labelTop)}" text-anchor="middle" font-size="10" font-weight="${st === 'pgvectorfast' ? '700' : '500'}" fill="${c.text}" pointer-events="none">${lbl}</text>`;
      });
    });

    svg += '</svg>';
    chartEl.innerHTML = svg;

    chartEl.querySelectorAll('.svg-bar').forEach((el) => {
      const m = barMeta[Number(el.dataset.idx)];
      el.addEventListener('mouseenter', (evt) => {
        el.style.opacity = '0.84';
        const vsPgv = m.pgvRow ? (m.r.qps / m.pgvRow.qps).toFixed(2) + '×' : '—';
        const ttRows = [
          ['Throughput', `${fmtNum(m.r.qps, 1)} QPS`],
          ['Warm range', `${fmtNum(m.r.qps_min, 1)} – ${fmtNum(m.r.qps_max, 1)} QPS`],
          ['Recall@10', m.r.recall_at_10.toFixed(4)],
          ['Mean / P95', `${m.r.mean_ms.toFixed(2)} / ${m.r.p95_ms.toFixed(2)} ms`],
          ['ef_search', String(m.r.ef_search)],
          ['vs. pgvector', vsPgv],
        ];
        if (mode === 'oom') ttRows.push(['Physical reads', `${m.r.timed_read_gib.toFixed(2)} GiB`]);
        showTooltip(evt, `${m.ds.label} · ${m.r.store_label}`, m.color, ttRows);
      });
      el.addEventListener('mousemove', moveTooltip);
      el.addEventListener('mouseleave', () => { el.style.opacity = '1'; hideTooltip(); });
    });

    legendEl.innerHTML = STORE_ORDER.map((st) =>
      `<span class="legend-item"><span class="legend-box" style="background:${STORE_COLORS[st]}"></span>${STORE_LABELS[st]}</span>`
    ).join('');

    hlEl.innerHTML = datasets.map((ds) => {
      const fast = rows.find((r) => r.dataset === ds.id && r.store === 'pgvectorfast');
      const pgv = rows.find((r) => r.dataset === ds.id && r.store === 'pgvector');
      const qd = rows.find((r) => r.dataset === ds.id && r.store === 'qdrant');
      const ratioPgv = (fast.qps / pgv.qps).toFixed(1);
      const ratioQd = (fast.qps / qd.qps).toFixed(1);
      return `<div class="hl-chip">
        <div class="hl-ds">${ds.label} (${ds.dimensions}D)</div>
        <div class="hl-ratio">${ratioPgv}× vs. pgvector</div>
        <div class="hl-meta">${ratioQd}× vs. Qdrant · R@10 ${fast.recall_at_10.toFixed(4)}</div>
      </div>`;
    }).join('');

    let tHtml = `<table class="data-table"><thead><tr>
      <th>Dataset</th><th>System</th><th class="num">ef_search</th><th class="num">Recall@10</th>
      <th class="num">QPS</th><th class="num">Mean (ms)</th><th class="num">P95 (ms)</th>
    </tr></thead><tbody>`;
    datasets.forEach((ds) => {
      ['pgvector', 'pgvectorfast', 'chroma', 'qdrant'].forEach((st) => {
        const r = rows.find((x) => x.dataset === ds.id && x.store === st);
        tHtml += `<tr class="${st === 'pgvectorfast' ? 'row-fast' : ''}">
          <td>${ds.label}</td><td>${r.store_label}</td><td class="num">${r.ef_search}</td>
          <td class="num">${r.recall_at_10.toFixed(4)}</td><td class="num">${fmtNum(r.qps, 1)}</td>
          <td class="num">${r.mean_ms.toFixed(3)}</td><td class="num">${r.p95_ms.toFixed(3)}</td>
        </tr>`;
      });
    });
    tHtml += '</tbody></table>';
    tableEl.innerHTML = tHtml;

    footEl.textContent = mode === 'oom'
      ? '2 GiB service RAM cap (incl. file cache) · PostgreSQL 1536 MiB shared_buffers + io_uring direct I/O · Warm repeats reported.'
      : '16 GiB service RAM cap (incl. file cache) · Float32 HNSW (M=16, ef_construction=64) · Matched Recall@10 across all engines.';
  }

  function renderFilteredBench(ramGib, chartEl, tableEl, legendEl, hlEl, footEl) {
    const sc = DATA.filtered_arxiv.find((s) => s.ram_gib === ramGib);
    const groups = sc.groups;
    const c = svgColors();
    const isLog = state.scale === 'log';

    const W = 980, H = 355;
    const pad = { top: 32, right: 20, bottom: 46, left: 70 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const maxVal = Math.max(...groups.map((g) => g.pgvectorfast_max));
    const minVal = Math.min(...groups.map((g) => g.pgvector_min));
    const yMin = isLog ? Math.pow(10, Math.floor(Math.log10(Math.max(0.05, minVal)))) : 0;
    const yMax = isLog ? Math.pow(10, Math.ceil(Math.log10(maxVal * 1.8))) : maxVal * 1.18;

    function yPos(val) {
      if (isLog) {
        const frac = (Math.log10(Math.max(yMin, val)) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin));
        return pad.top + plotH * (1 - frac);
      }
      return pad.top + plotH * (1 - val / yMax);
    }

    const ticks = [];
    if (isLog) {
      for (let e = Math.round(Math.log10(yMin)); Math.pow(10, e) <= yMax * 1.01; e++) ticks.push(Math.pow(10, e));
    } else {
      const step = maxVal > 2000 ? 500 : (maxVal > 150 ? 50 : 20);
      for (let v = 0; v <= yMax; v += step) ticks.push(v);
    }

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
    ticks.forEach((t) => {
      const y = yPos(t);
      svg += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="${c.grid}" stroke-width="1"/>`;
      svg += `<text x="${pad.left - 10}" y="${y + 4}" text-anchor="end" font-size="11.5" fill="${c.muted}" font-family="var(--font-mono)">${t < 1 ? t : fmtNum(t)}</text>`;
    });
    svg += `<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="${c.axis}" stroke-width="1.2"/>`;
    svg += `<line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="${c.axis}" stroke-width="1.2"/>`;
    svg += `<text transform="rotate(-90)" x="${-(pad.top + plotH / 2)}" y="18" text-anchor="middle" font-size="12" font-weight="600" fill="${c.muted}">QPS (median of 3 repeats${isLog ? ', log' : ''})</text>`;

    const groupW = plotW / groups.length;
    const barW = 46, gap = 8;
    const meta = [];
    groups.forEach((g, gi) => {
      const cx = pad.left + (gi + 0.5) * groupW;
      svg += `<text x="${cx}" y="${pad.top + plotH + 24}" text-anchor="middle" font-size="13" font-weight="700" fill="${c.text}">${g.filter}</text>`;
      [
        { key: 'pgvector', val: g.pgvector_qps, lo: g.pgvector_min, hi: g.pgvector_max, rec: g.recall_stock },
        { key: 'pgvectorfast', val: g.pgvectorfast_qps, lo: g.pgvectorfast_min, hi: g.pgvectorfast_max, rec: g.recall_fast },
      ].forEach((s, si) => {
        const x = cx - barW - gap / 2 + si * (barW + gap);
        const y = yPos(s.val);
        const bh = Math.max(2, pad.top + plotH - y);
        const idx = meta.length;
        meta.push({ g, s, color: STORE_COLORS[s.key] });
        svg += `<rect class="svg-bar" data-idx="${idx}" x="${x}" y="${y}" width="${barW}" height="${bh}" rx="3" fill="${STORE_COLORS[s.key]}" style="cursor:pointer"/>`;
        const lbl = s.val >= 100 ? fmtNum(s.val, 0) : fmtNum(s.val, 2);
        svg += `<text x="${x + barW / 2}" y="${Math.max(pad.top - 4, y - 6)}" text-anchor="middle" font-size="11.5" font-weight="${si ? '700' : '500'}" fill="${c.text}" pointer-events="none">${lbl}</text>`;
      });
    });
    svg += '</svg>';
    chartEl.innerHTML = svg;

    chartEl.querySelectorAll('.svg-bar').forEach((el) => {
      const m = meta[Number(el.dataset.idx)];
      el.addEventListener('mouseenter', (evt) => {
        showTooltip(evt, `ArXiv (${ramGib} GiB) · ${m.g.filter} · ${m.s.key}`, m.color, [
          ['Median QPS', fmtNum(m.s.val, 2)],
          ['Repeat range', `${fmtNum(m.s.lo, 2)} – ${fmtNum(m.s.hi, 2)}`],
          ['Recall@10', m.s.rec],
          ['Speedup', m.g.speedup.toFixed(2) + '×'],
        ]);
      });
      el.addEventListener('mousemove', moveTooltip);
      el.addEventListener('mouseleave', hideTooltip);
    });

    legendEl.innerHTML = ['pgvector', 'pgvectorfast'].map((st) =>
      `<span class="legend-item"><span class="legend-box" style="background:${STORE_COLORS[st]}"></span>${STORE_LABELS[st]}</span>`
    ).join('');

    hlEl.innerHTML = groups.map((g) => `<div class="hl-chip">
      <div class="hl-ds">${g.filter}</div>
      <div class="hl-ratio">${g.speedup.toFixed(2)}× speedup</div>
      <div class="hl-meta">${fmtNum(g.pgvectorfast_qps, 2)} vs ${fmtNum(g.pgvector_qps, 2)} QPS · R@10 ${g.recall_fast}</div>
    </div>`).join('');

    tableEl.innerHTML = `<table class="data-table"><thead><tr>
      <th>Filter</th><th class="num">pgvector QPS</th><th class="num">pgvectorfast QPS</th>
      <th class="num">Speedup</th><th class="num">Recall@10 (stock / fast)</th>
    </tr></thead><tbody>` + groups.map((g) => `<tr class="${g.filter === 'Balanced mix' ? 'row-fast' : ''}">
      <td>${g.filter}</td><td class="num">${fmtNum(g.pgvector_qps, 2)}</td>
      <td class="num">${fmtNum(g.pgvectorfast_qps, 2)}</td><td class="num">${g.speedup.toFixed(2)}×</td>
      <td class="num">${g.recall_stock} / ${g.recall_fast}</td>
    </tr>`).join('') + '</tbody></table>';

    footEl.textContent = `ArXiv 2.14M × 384D cosine with category, date-range, and submitter filters under ${ramGib} GiB RAM (PostgreSQL 18.7).`;
  }

  function renderIvfflatBench(chartEl, tableEl, legendEl, hlEl, footEl) {
    const items = DATA.ivfflat.datasets;
    const c = svgColors();
    const W = 900, H = 335;
    const pad = { top: 32, right: 26, bottom: 48, left: 70 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const yMax = 22;
    const yPos = (v) => pad.top + plotH * (1 - v / yMax);

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
    [0, 5, 10, 15, 20].forEach((t) => {
      const y = yPos(t);
      svg += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="${c.grid}" stroke-width="1"/>`;
      svg += `<text x="${pad.left - 10}" y="${y + 4}" text-anchor="end" font-size="11.5" fill="${c.muted}" font-family="var(--font-mono)">${t} ms</text>`;
    });
    svg += `<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="${c.axis}" stroke-width="1.2"/>`;
    svg += `<line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="${c.axis}" stroke-width="1.2"/>`;
    svg += `<text transform="rotate(-90)" x="${-(pad.top + plotH / 2)}" y="18" text-anchor="middle" font-size="12" font-weight="600" fill="${c.muted}">Median Latency ms (lower is better)</text>`;

    const groupW = plotW / items.length;
    const barW = 68, gap = 14;
    const meta = [];
    items.forEach((d, di) => {
      const cx = pad.left + (di + 0.5) * groupW;
      svg += `<text x="${cx}" y="${pad.top + plotH + 22}" text-anchor="middle" font-size="13.5" font-weight="700" fill="${c.text}">${d.name}</text>`;
      svg += `<text x="${cx}" y="${pad.top + plotH + 39}" text-anchor="middle" font-size="11" fill="${c.muted}">${d.dimensions}D · Recall@3 = ${d.recall_at_3}</text>`;
      [
        { key: 'pgvector', val: d.pgvector_median_ms },
        { key: 'pgvectorfast', val: d.pgvectorfast_median_ms },
      ].forEach((s, si) => {
        const x = cx - barW - gap / 2 + si * (barW + gap);
        const y = yPos(s.val);
        const idx = meta.length;
        meta.push({ d, s, color: STORE_COLORS[s.key] });
        svg += `<rect class="svg-bar" data-idx="${idx}" x="${x}" y="${y}" width="${barW}" height="${pad.top + plotH - y}" rx="4" fill="${STORE_COLORS[s.key]}" style="cursor:pointer"/>`;
        svg += `<text x="${x + barW / 2}" y="${y - 7}" text-anchor="middle" font-size="12.5" font-weight="${si ? '700' : '500'}" fill="${c.text}" pointer-events="none">${s.val.toFixed(2)} ms</text>`;
      });
    });
    svg += '</svg>';
    chartEl.innerHTML = svg;

    chartEl.querySelectorAll('.svg-bar').forEach((el) => {
      const m = meta[Number(el.dataset.idx)];
      const pct = ((1 - m.d.pgvectorfast_median_ms / m.d.pgvector_median_ms) * 100).toFixed(1);
      el.addEventListener('mouseenter', (evt) => {
        showTooltip(evt, `${m.d.name} · ${m.s.key}`, m.color, [
          ['Median latency', `${m.s.val.toFixed(2)} ms`],
          ['Recall@3', String(m.d.recall_at_3)],
          ['Latency reduction', `-${pct}%`],
        ]);
      });
      el.addEventListener('mousemove', moveTooltip);
      el.addEventListener('mouseleave', hideTooltip);
    });

    legendEl.innerHTML = ['pgvector', 'pgvectorfast'].map((st) =>
      `<span class="legend-item"><span class="legend-box" style="background:${STORE_COLORS[st]}"></span>${STORE_LABELS[st]}</span>`
    ).join('');

    hlEl.innerHTML = items.map((d) => {
      const pct = ((1 - d.pgvectorfast_median_ms / d.pgvector_median_ms) * 100).toFixed(1);
      return `<div class="hl-chip">
        <div class="hl-ds">${d.name} (${d.dimensions}D)</div>
        <div class="hl-ratio">-${pct}% latency</div>
        <div class="hl-meta">${d.pgvectorfast_median_ms.toFixed(2)} ms vs. ${d.pgvector_median_ms.toFixed(2)} ms · Recall@3 ${d.recall_at_3}</div>
      </div>`;
    }).join('');

    tableEl.innerHTML = `<table class="data-table"><thead><tr>
      <th>Dataset</th><th class="num">Dimensions</th><th class="num">Recall@3</th>
      <th class="num">pgvector (ms)</th><th class="num">pgvectorfast (ms)</th><th class="num">Reduction</th>
    </tr></thead><tbody>` + items.map((d) => {
      const pct = ((1 - d.pgvectorfast_median_ms / d.pgvector_median_ms) * 100).toFixed(1);
      return `<tr class="row-fast"><td>${d.name}</td><td class="num">${d.dimensions}</td><td class="num">${d.recall_at_3}</td>
        <td class="num">${d.pgvector_median_ms.toFixed(2)}</td><td class="num">${d.pgvectorfast_median_ms.toFixed(2)}</td><td class="num">-${pct}%</td></tr>`;
    }).join('') + '</tbody></table>';

    footEl.textContent = `IVFFlat scan latency with shared_buffers = ${DATA.ivfflat.shared_buffers_gb} GB (Calico buffer pool speedup).`;
  }

  function renderOlapBench(chartEl, tableEl, legendEl, hlEl, footEl) {
    const sizes = DATA.analytical.row_sizes_bytes;
    const series = DATA.analytical.series;
    const c = svgColors();

    const W = 980, H = 355;
    const pad = { top: 28, right: 24, bottom: 48, left: 66 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const yMin = 0.9, yMax = 3.2;
    const xPos = (idx) => pad.left + (idx / (sizes.length - 1)) * plotW;
    const yPos = (v) => pad.top + plotH * (1 - (v - yMin) / (yMax - yMin));

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
    [1.0, 1.5, 2.0, 2.5, 3.0].forEach((t) => {
      const y = yPos(t);
      svg += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="${c.grid}" stroke-width="${t === 1 ? '1.3' : '1'}" stroke-dasharray="${t === 1 ? '5,4' : ''}"/>`;
      svg += `<text x="${pad.left - 10}" y="${y + 4}" text-anchor="end" font-size="11.5" fill="${c.muted}" font-family="var(--font-mono)">${t.toFixed(1)}×</text>`;
    });
    svg += `<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="${c.axis}" stroke-width="1.2"/>`;
    svg += `<line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="${c.axis}" stroke-width="1.2"/>`;
    svg += `<text transform="rotate(-90)" x="${-(pad.top + plotH / 2)}" y="18" text-anchor="middle" font-size="12" font-weight="600" fill="${c.muted}">Speedup vs. Stock PostgreSQL</text>`;

    sizes.forEach((sz, i) => {
      svg += `<text x="${xPos(i)}" y="${pad.top + plotH + 22}" text-anchor="middle" font-size="11.5" font-family="var(--font-mono)" fill="${c.text}">${sz} B</text>`;
    });
    svg += `<text x="${pad.left + plotW / 2}" y="${pad.top + plotH + 40}" text-anchor="middle" font-size="11.5" fill="${c.muted}">Row Width (Bytes)</text>`;

    const ptMeta = [];
    series.forEach((s, si) => {
      const color = OLAP_COLORS[si % OLAP_COLORS.length];
      const pts = s.speedups.map((v, i) => `${xPos(i)},${yPos(v)}`).join(' ');
      svg += `<polyline fill="none" stroke="${color}" stroke-width="2.5" points="${pts}"/>`;
      s.speedups.forEach((v, i) => {
        const idx = ptMeta.length;
        ptMeta.push({ label: s.label, sz: sizes[i], v, color });
        svg += `<circle class="svg-pt" data-idx="${idx}" cx="${xPos(i)}" cy="${yPos(v)}" r="4.6" fill="${color}" stroke="#fff" stroke-width="1.4" style="cursor:pointer"/>`;
      });
    });
    svg += '</svg>';
    chartEl.innerHTML = svg;

    chartEl.querySelectorAll('.svg-pt').forEach((el) => {
      const m = ptMeta[Number(el.dataset.idx)];
      el.addEventListener('mouseenter', (evt) => {
        showTooltip(evt, m.label, m.color, [
          ['Row width', `${m.sz} B`],
          ['Speedup vs. Stock PG', `${m.v.toFixed(2)}×`],
        ]);
      });
      el.addEventListener('mousemove', moveTooltip);
      el.addEventListener('mouseleave', hideTooltip);
    });

    legendEl.innerHTML = series.map((s, si) =>
      `<span class="legend-item"><span class="legend-box" style="background:${OLAP_COLORS[si % OLAP_COLORS.length]}"></span>${s.label}</span>`
    ).join('');

    hlEl.innerHTML = series.map((s) => {
      const maxS = Math.max(...s.speedups);
      return `<div class="hl-chip">
        <div class="hl-ds">${s.label}</div>
        <div class="hl-ratio">${maxS.toFixed(2)}×</div>
        <div class="hl-meta">at 6,144 B rows (1.03×–${maxS.toFixed(2)}× across sizes)</div>
      </div>`;
    }).join('');

    tableEl.innerHTML = `<table class="data-table"><thead><tr>
      <th>PostgreSQL Operator</th>${sizes.map((s) => `<th class="num">${s} B</th>`).join('')}
    </tr></thead><tbody>` + series.map((s, si) => `<tr class="${si === 0 ? 'row-fast' : ''}">
      <td>${s.label}</td>${s.speedups.map((v) => `<td class="num">${v.toFixed(2)}×</td>`).join('')}
    </tr>`).join('') + '</tbody></table>';

    footEl.textContent = `Standard SQL scans and joins across PostgreSQL relations with shared_buffers = ${DATA.analytical.shared_buffers_gb} GB after CALL calico.activate().`;
  }

  /* Architecture Widget 1: Responsive HTML/CSS Calico vs Stock PG Pipeline */
  function initCalicoWidget() {
    const btns = document.querySelectorAll('#calico-mode-tabs .tab-btn');
    btns.forEach((btn) => {
      btn.addEventListener('click', () => {
        state.calicoMode = btn.dataset.calico;
        btns.forEach((b) => b.classList.toggle('active', b === btn));
        renderCalicoDiagram();
      });
    });
    renderCalicoDiagram();
  }

  function renderCalicoDiagram() {
    const host = document.getElementById('calico-diagram');
    const isCalico = state.calicoMode === 'calico';
    const steps = isCalico
      ? [
          { badge: 'Batched', tone: 'tone-blue', title: 'HNSW Neighbor Batch', desc: 'Group 16–32 neighbor page IDs at each graph hop.' },
          { badge: 'Zero Hash Lock', tone: 'tone-accent', title: 'Direct Array + Prefix Cache', desc: 'Two-level direct array lookup with ~100% prefix cache hit.' },
          { badge: 'Zero Atomics', tone: 'tone-accent', title: 'Lock-Free Optimistic Read', desc: '64-bit version validation with no atomic pin/unpin traffic.' },
          { badge: 'MLP + ILP', tone: 'tone-green', title: 'CPU Prefetch + io_uring AIO', desc: 'Overlap L2 cache prefetches with batched async NVMe reads.' },
        ]
      : [
          { badge: 'Serial', tone: 'tone-muted', title: 'Single Neighbor Lookup', desc: 'Resolve one HNSW neighbor page at a time.' },
          { badge: 'Lock Contention', tone: 'tone-danger', title: 'Partitioned Hash Table', desc: 'Hash BufferTag and acquire shared partition LWLock.' },
          { badge: 'Cache-Line Bounce', tone: 'tone-danger', title: 'Atomic Pin & Content Lock', desc: 'Increment atomic refcount and lock buffer content.' },
          { badge: 'Serial Latency', tone: 'tone-danger', title: 'Synchronous 8 KiB Read', desc: 'Stall on DRAM miss or single synchronous NVMe read.' },
        ];

    const parts = [];
    steps.forEach((st, i) => {
      parts.push(`<div class="pipe-step ${st.tone}">
        <span class="pipe-badge">${st.badge}</span>
        <div class="pipe-title">${st.title}</div>
        <div class="pipe-desc">${st.desc}</div>
      </div>`);
      if (i < steps.length - 1) parts.push('<div class="pipe-arrow" aria-hidden="true">→</div>');
    });
    host.innerHTML = `<div class="pipeline-flow">${parts.join('')}</div>`;
  }

  /* Architecture Widget 2: MorphCache Interactive Skew & RAM Simulator */
  function initMorphCacheSim() {
    const grid = document.getElementById('mc-tile-grid');
    for (let i = 0; i < 64; i++) {
      const div = document.createElement('div');
      div.className = 'mc-tile';
      grid.appendChild(div);
    }
    const ramSlider = document.getElementById('mc-ram-slider');
    const skewSlider = document.getElementById('mc-skew-slider');

    function update() {
      const ram = Number(ramSlider.value);
      const skew = Number(skewSlider.value);
      document.getElementById('mc-ram-val').textContent = `${ram} GiB`;
      document.getElementById('mc-skew-val').textContent =
        skew >= 70 ? 'High (Realistic)' : (skew >= 35 ? 'Moderate' : 'Uniform');

      const pressure = Math.max(0, Math.min(1, (10 - ram) / 8));
      const skewFrac = skew / 100;

      const highShare = Math.max(0.12, Math.min(0.85, (1 - pressure * 0.72) * (0.45 + 0.55 * (1 - skewFrac * 0.5))));
      const midShare = pressure > 0.1 ? Math.min(0.42, 0.18 + pressure * 0.22) : Math.max(0.08, 1 - highShare);
      const cachedTotal = Math.min(1.0, ram >= 10 ? 1.0 : Math.min(0.97, 0.76 + 0.03 * ram + 0.14 * skewFrac));

      const highCount = Math.round(64 * Math.min(highShare, cachedTotal));
      const remAfterHigh = Math.max(0, Math.round(64 * cachedTotal) - highCount);
      const midCount = Math.min(remAfterHigh, Math.round(64 * midShare));
      const compactCount = Math.max(0, Math.round(64 * cachedTotal) - highCount - midCount);

      const tiles = grid.children;
      for (let i = 0; i < 64; i++) {
        let cls = 'mc-tile ';
        if (i < highCount) cls += 'tier-high';
        else if (i < highCount + midCount) cls += 'tier-mid';
        else if (i < highCount + midCount + compactCount) cls += 'tier-compact';
        else cls += 'tier-disk';
        tiles[i].className = cls;
      }

      document.getElementById('mc-cov-val').textContent = Math.round(cachedTotal * 100) + '%';
      document.getElementById('mc-hp-val').textContent = Math.round((highCount / 64) * 100) + '%';
      document.getElementById('mc-io-val').textContent =
        ram >= 10 ? 'In-RAM' : `~${Math.round(6 + 10 * skewFrac + (10 - ram) * 0.8)}×`;
    }

    ramSlider.addEventListener('input', update);
    skewSlider.addEventListener('input', update);
    update();
  }

  async function boot() {
    initTheme();
    initCopy();
    initInstallTabs();
    initBenchControls();
    initCalicoWidget();
    initMorphCacheSim();

    try {
      const res = await fetch('data/benchmarks.json');
      DATA = await res.json();
      syncHeroKpis();
      syncBenchButtons();
      renderBench();
    } catch (_) {
      document.getElementById('bench-chart-container').innerHTML =
        '<p style="color:var(--text-muted);padding:12px">Unable to load benchmark data.</p>';
    }
  }

  boot();
})();
