#!/usr/bin/env python3
"""Zero-dependency static site builder for pgvectorfast.

Syncs exact benchmark JSONs from bench/hnsw/results/ and bench/figure_data.json
into website/data/benchmarks.json, copies chart assets, and generates static
HTML documentation pages from BENCHMARKS.md, MORPHCACHE.md, PGVECTOR.md,
and the signed APT repository page.
"""
from __future__ import annotations

import html
import json
import re
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEBSITE = ROOT / "website"
DOCS_OUT = WEBSITE / "docs"
DATA_OUT = WEBSITE / "data"
ASSETS_OUT = WEBSITE / "assets"

sys.path.insert(0, str(ROOT / "bench" / "hnsw"))
from hnsw_data import DATASETS  # noqa: E402

NAMES = {
    "pgvector": "pgvector",
    "pgvectorfast": "pgvectorfast",
    "chroma": "Chroma",
    "qdrant": "Qdrant",
}
STORES = ("pgvector", "pgvectorfast", "chroma", "qdrant")
METRICS = ("qps", "mean_ms", "median_ms", "p95_ms", "p99_ms", "recall_at_10")


def read_hnsw_rows(results_dir: Path, datasets: list[str]) -> list[dict]:
    rows = []
    for mode in ("inmem", "oom"):
        for ds in datasets:
            for st in STORES:
                rerun_mode = "inmem" if mode == "inmem" else "paging"
                paged = results_dir / "chroma-paging" / f"chroma-{ds}-{rerun_mode}.json"
                path = paged if (st == "chroma" and paged.is_file()) else (results_dir / f"{st}-{ds}-{mode}.json")
                r = json.loads(path.read_text(encoding="utf-8"))
                steady = r["repeats"][1:]
                row = {
                    "dataset": ds,
                    "mode": mode,
                    "store": st,
                    "ef_search": r["ef_search"],
                    "timed_read_bytes": r["timed_read_bytes"],
                    "qps_min": min(x["qps"] for x in steady),
                    "qps_max": max(x["qps"] for x in steady),
                }
                for field in METRICS:
                    row[field] = statistics.mean(x[field] for x in steady)
                rows.append(row)
    return rows

DOC_PAGES = [
    ("benchmarks.html", "Benchmarks & Methodology", "BENCHMARKS.md",
     "Matched-recall HNSW, filtered ArXiv, IVFFlat, and PostgreSQL OLAP benchmark results."),
    ("morphcache.html", "MorphCache Design", "MORPHCACHE.md",
     "Architecture of MorphCache, pgvectorfast's adaptive-precision shared-memory vector and graph cache."),
    ("pgvector.html", "pgvector SQL Reference", "PGVECTOR.md",
     "Complete pgvector SQL types, distance operators, HNSW/IVFFlat parameters, and iterative scan guide."),
    ("apt.html", "Debian APT Repository", None,
     "Signed Debian trixie and bookworm x86-64 APT packages for pgvectorfast."),
]

LOGO_SVG = """<svg width="28" height="28" viewBox="0 0 32 32" fill="none" aria-hidden="true">
  <line x1="2.0" y1="10.8" x2="8.4" y2="10.8" stroke="#f58518" stroke-width="2.3" stroke-linecap="round"/>
  <line x1="4.0" y1="15.6" x2="8.2" y2="15.6" stroke="#f58518" stroke-width="2.3" stroke-linecap="round"/>
  <line x1="2.4" y1="20.4" x2="8.8" y2="20.4" stroke="#fb923c" stroke-width="2.0" stroke-linecap="round"/>
  <path d="M11.6 10.6 C11.8 7.3 15.0 5.8 19.0 5.8 C23.4 5.8 25.8 8.5 25.8 12.6 L25.8 18.8 C25.8 20.6 27.0 21.3 28.4 20.2 L29.8 22.2 C27.4 24.4 23.2 24.0 22.3 20.5 L21.8 25.8 L16.2 25.8 L16.2 21.6 L12.8 21.6 C10.6 21.6 9.5 19.5 9.5 16.2 C9.5 13.0 10.3 11.4 11.6 10.6 Z" fill="#356c9c"/>
  <path d="M13.5 13.0 L18.0 9.6 L22.0 11.8 M13.5 13.0 L13.4 18.0 L18.4 16.8 L22.0 11.8 M13.5 13.0 L18.4 16.8" stroke="#ffffff" stroke-opacity="0.72" stroke-width="1.05" stroke-linecap="round" stroke-linejoin="round"/>
  <line x1="18.0" y1="9.6" x2="22.0" y2="11.8" stroke="#fb923c" stroke-width="1.35" stroke-linecap="round"/>
  <circle cx="13.5" cy="13.0" r="1.4" fill="#ffffff"/>
  <circle cx="13.4" cy="18.0" r="1.25" fill="#bae6fd"/>
  <circle cx="18.0" cy="9.6" r="1.35" fill="#bae6fd"/>
  <circle cx="18.4" cy="16.8" r="1.3" fill="#bae6fd"/>
  <circle cx="22.0" cy="11.8" r="1.85" fill="#f58518"/>
  <circle cx="22.0" cy="11.8" r="0.75" fill="#ffffff"/>
  <path d="M21.2 18.7 Q24.1 19.6 26.2 17.6" stroke="#f58518" stroke-width="1.75" stroke-linecap="round"/>
</svg>"""


def load_meta() -> dict:
    return json.loads((ROOT / "META.json").read_text(encoding="utf-8"))


def build_benchmark_data(version: str) -> dict:
    results_dir = ROOT / "bench" / "hnsw" / "results"
    datasets = [d for d in ("sift10m", "deep10m", "dpr1m", "cohere1m", "dbpedia")
                if (results_dir / f"{d}-query-split.json").is_file()]
    plotted = read_hnsw_rows(results_dir, datasets)

    hnsw_datasets = []
    for ds in datasets:
        spec = DATASETS[ds]
        hnsw_datasets.append({
            "id": ds,
            "label": spec.label,
            "count": spec.count,
            "dimensions": spec.dimensions,
            "distance": spec.distance,
            "target_recall": spec.target,
        })

    hnsw_modes: dict[str, dict] = {}
    for mode in ("inmem", "oom"):
        entries = []
        for r in plotted:
            if r["mode"] != mode:
                continue
            entries.append({
                "dataset": r["dataset"],
                "store": r["store"],
                "store_label": NAMES[r["store"]],
                "ef_search": r["ef_search"],
                "recall_at_10": round(r["recall_at_10"], 4),
                "qps": round(r["qps"], 1),
                "qps_min": round(r["qps_min"], 1),
                "qps_max": round(r["qps_max"], 1),
                "mean_ms": round(r["mean_ms"], 3),
                "p95_ms": round(r["p95_ms"], 3),
                "timed_read_gib": round(r["timed_read_bytes"] / (1024 ** 3), 2),
            })
        hnsw_modes[mode] = entries

    fig_data = json.loads((ROOT / "bench" / "figure_data.json").read_text(encoding="utf-8"))

    # Add medians and recall notes from BENCHMARKS.md for ArXiv filtered search
    arxiv_recalls = {
        (16, "Category"): ("0.9333", "0.9330"),
        (16, "Date range"): ("0.9783", "0.9783"),
        (16, "Submitter"): ("1.0000", "1.0000"),
        (16, "Balanced mix"): ("0.9706", "0.9704"),
        (2, "Category"): ("0.9280", "0.9270"),
        (2, "Date range"): ("0.9670", "0.9670"),
        (2, "Submitter"): ("1.0000", "1.0000"),
        (2, "Balanced mix"): ("0.9650", "0.9647"),
    }
    filtered_scenarios = []
    for sc in fig_data["filtered_arxiv"]["scenarios"]:
        ram = sc["ram_gib"]
        groups = []
        for g in sc["groups"]:
            pgv_med = statistics.median(g["pgvector_qps"])
            fast_med = statistics.median(g["pgvectorfast_qps"])
            r_stock, r_fast = arxiv_recalls[(ram, g["filter"])]
            groups.append({
                "filter": g["filter"],
                "pgvector_qps": round(pgv_med, 2),
                "pgvector_min": round(min(g["pgvector_qps"]), 2),
                "pgvector_max": round(max(g["pgvector_qps"]), 2),
                "pgvectorfast_qps": round(fast_med, 2),
                "pgvectorfast_min": round(min(g["pgvectorfast_qps"]), 2),
                "pgvectorfast_max": round(max(g["pgvectorfast_qps"]), 2),
                "speedup": round(fast_med / pgv_med, 2),
                "recall_stock": r_stock,
                "recall_fast": r_fast,
            })
        filtered_scenarios.append({"ram_gib": ram, "groups": groups})

    # Summary hero KPIs computed directly from the verified numbers
    def ratio_range(mode: str, baseline: str) -> tuple[float, float, str]:
        min_r, best_r, best_ds = float("inf"), 0.0, ""
        for ds in datasets:
            fast = next(x for x in hnsw_modes[mode] if x["dataset"] == ds and x["store"] == "pgvectorfast")
            base = next(x for x in hnsw_modes[mode] if x["dataset"] == ds and x["store"] == baseline)
            ratio = fast["qps"] / base["qps"]
            if ratio < min_r:
                min_r = ratio
            if ratio > best_r:
                best_r, best_ds = ratio, DATASETS[ds].label
        return round(min_r, 1), round(best_r, 1), best_ds

    inmem_pgv_min, inmem_pgv_max, inmem_pgv_ds = ratio_range("inmem", "pgvector")
    _, oom_pgv_max, oom_pgv_ds = ratio_range("oom", "pgvector")
    _, inmem_qd_max, _ = ratio_range("inmem", "qdrant")
    _, oom_qd_max, _ = ratio_range("oom", "qdrant")

    payload = {
        "version": version,
        "summary": {
            "inmem_min_vs_pgvector": inmem_pgv_min,
            "inmem_max_vs_pgvector": inmem_pgv_max,
            "inmem_max_dataset": inmem_pgv_ds,
            "inmem_max_vs_qdrant": inmem_qd_max,
            "oom_max_vs_pgvector": oom_pgv_max,
            "oom_max_dataset": oom_pgv_ds,
            "oom_max_vs_qdrant": oom_qd_max,
            "filtered_16g_speedup": 4.63,
            "filtered_2g_speedup": 9.29,
            "olap_max_speedup": 2.99,
        },
        "hnsw": {
            "datasets": hnsw_datasets,
            "inmem": hnsw_modes["inmem"],
            "oom": hnsw_modes["oom"],
        },
        "filtered_arxiv": filtered_scenarios,
        "ivfflat": fig_data["ivfflat"],
        "analytical": fig_data["analytical"],
    }
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    (DATA_OUT / "benchmarks.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def slugify(text: str) -> str:
    clean = re.sub(r"`([^`]*)`", r"\1", text)
    clean = re.sub(r"<[^>]+>", "", clean)
    clean = re.sub(r"[^a-zA-Z0-9\s-]", "", clean).strip().lower()
    return re.sub(r"[\s-]+", "-", clean) or "section"


def rewrite_href(href: str) -> str:
    if href.startswith(("http://", "https://", "mailto:", "#")):
        return href
    mapping = {
        "BENCHMARKS.md": "benchmarks.html",
        "MORPHCACHE.md": "morphcache.html",
        "PGVECTOR.md": "pgvector.html",
        "README.md": "../index.html",
    }
    base, sep, frag = href.partition("#")
    if base in mapping:
        return mapping[base] + (sep + frag if sep else "")
    if base.startswith("assets/"):
        return "../" + href
    return f"https://github.com/mitdbg/pgvectorfast/blob/master/{href}"


def render_inline(text: str) -> str:
    tokens: list[str] = []

    def stash(snippet: str) -> str:
        idx = len(tokens)
        tokens.append(snippet)
        return f"\x00TOK{idx}\x00"

    # Inline code first so markdown inside backticks stays literal
    text = re.sub(
        r"`([^`]+)`",
        lambda m: stash(f"<code>{html.escape(m.group(1))}</code>"),
        text,
    )
    # Images
    text = re.sub(
        r"!\[([^\]]*)\]\(([^)]+)\)",
        lambda m: stash(f'<img src="{html.escape(rewrite_href(m.group(2)))}" alt="{html.escape(m.group(1))}">'),
        text,
    )
    # Links
    text = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: stash(
            f'<a href="{html.escape(rewrite_href(m.group(2)))}"'
            + (' target="_blank" rel="noopener"' if m.group(2).startswith(("http://", "https://")) else "")
            + f">{render_inline_plain(m.group(1))}</a>"
        ),
        text,
    )
    text = render_inline_plain(text)
    for idx, snippet in enumerate(tokens):
        text = text.replace(f"\x00TOK{idx}\x00", snippet)
    return text


def render_inline_plain(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)
    return text


def render_markdown(md_text: str) -> tuple[str, list[tuple[int, str, str]]]:
    lines = md_text.splitlines()
    out: list[str] = []
    toc: list[tuple[int, str, str]] = []
    used_slugs: dict[str, int] = {}
    i = 0
    n = len(lines)

    def unique_slug(raw: str) -> str:
        s = slugify(raw)
        cnt = used_slugs.get(s, 0)
        used_slugs[s] = cnt + 1
        return s if cnt == 0 else f"{s}-{cnt}"

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            i += 1
            code_lines = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            cls = f' class="language-{html.escape(lang)}"' if lang else ""
            out.append(f"<pre><code{cls}>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            title_raw = hm.group(2).strip()
            slug = unique_slug(title_raw)
            if lvl in (2, 3):
                toc.append((lvl, slug, re.sub(r"`([^`]*)`", r"\1", title_raw)))
            out.append(f'<h{lvl} id="{slug}">{render_inline(title_raw)}</h{lvl}>')
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^[-*_]{3,}$", stripped):
            out.append("<hr>")
            i += 1
            continue

        # Markdown table
        if "|" in line and i + 1 < n and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1]):
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            i += 2
            body_rows = []
            while i < n and "|" in lines[i] and lines[i].strip():
                body_rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            thead = "".join(f"<th>{render_inline(c)}</th>" for c in header)
            tbody = "".join(
                "<tr>" + "".join(f"<td>{render_inline(c)}</td>" for c in row) + "</tr>"
                for row in body_rows
            )
            out.append(f"<table><thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody></table>")
            continue

        # Blockquote
        if stripped.startswith(">"):
            qlines = []
            while i < n and lines[i].strip().startswith(">"):
                qlines.append(lines[i].strip()[1:].lstrip())
                i += 1
            out.append(f"<blockquote><p>{render_inline(' '.join(qlines))}</p></blockquote>")
            continue

        # Unordered / Ordered list
        if re.match(r"^[-*+]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
            ordered = bool(re.match(r"^\d+\.\s+", stripped))
            tag = "ol" if ordered else "ul"
            pat = r"^\d+\.\s+(.*)$" if ordered else r"^[-*+]\s+(.*)$"
            items = []
            while i < n:
                cur = lines[i].strip()
                m = re.match(pat, cur)
                if m:
                    items.append([m.group(1)])
                    i += 1
                elif cur and lines[i].startswith(("  ", "\t")) and items:
                    items[-1].append(cur)
                    i += 1
                else:
                    break
            li_html = "".join(f"<li>{render_inline(' '.join(parts))}</li>" for parts in items)
            out.append(f"<{tag}>{li_html}</{tag}>")
            continue

        # Paragraph
        plines = []
        while i < n:
            cur = lines[i].strip()
            if (not cur or cur.startswith(("```", "#", ">")) or
                    re.match(r"^[-*+]\s+", cur) or re.match(r"^\d+\.\s+", cur) or
                    ("|" in lines[i] and i + 1 < n and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1]))):
                break
            plines.append(cur)
            i += 1
        out.append(f"<p>{render_inline(' '.join(plines))}</p>")

    return "\n".join(out), toc


def render_apt_body(version: str) -> tuple[str, list[tuple[int, str, str]]]:
    body = f"""
<h1 id="debian-apt-repository">pgvectorfast Debian APT Repository</h1>
<p>Signed Debian 12 (<code>bookworm</code>) and Debian 13 (<code>trixie</code>) x86-64 (<code>amd64</code>) packages for <code>postgresql-18-pgvectorfast</code>, hosted directly at <code>https://mitdbg.github.io/pgvectorfast</code> alongside this site.</p>
<p>Packages declare <code>Conflicts</code>, <code>Replaces</code>, and <code>Provides</code> for <code>postgresql-18-pgvector</code> and depend on matching <code>postgresql-18-dbgsym</code> symbols from the PostgreSQL PGDG APT repository.</p>

<h2 id="quick-install">Quick Install (Debian 12 / 13)</h2>
<p>1. Ensure the <a href="https://wiki.postgresql.org/wiki/Apt" target="_blank" rel="noopener">PostgreSQL PGDG APT repository</a> is enabled.</p>
<p>2. Add the <code>pgvectorfast</code> signing key and APT source, then install:</p>
<pre><code class="language-sh">sudo install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://mitdbg.github.io/pgvectorfast/pgvectorfast.asc | sudo tee /etc/apt/keyrings/pgvectorfast.asc &gt;/dev/null
echo "deb [signed-by=/etc/apt/keyrings/pgvectorfast.asc] https://mitdbg.github.io/pgvectorfast $(. /etc/os-release &amp;&amp; echo "$VERSION_CODENAME") main" | sudo tee /etc/apt/sources.list.d/pgvectorfast.list
sudo apt-get update
sudo apt-get install -y postgresql-18-pgvectorfast</code></pre>

<h2 id="signing-keys">Public Signing Keys</h2>
<ul>
  <li>ASCII-armored GPG key: <a href="../pgvectorfast.asc"><code>pgvectorfast.asc</code></a></li>
  <li>Binary GPG keyring: <a href="../pgvectorfast.gpg"><code>pgvectorfast.gpg</code></a></li>
</ul>

<h2 id="ubuntu-note">Ubuntu Note</h2>
<p>Ubuntu PGDG packages compile PostgreSQL with <code>-flto=auto</code>, which inlines internal buffer-manager routines that Calico hooks at startup. On Ubuntu, use the <a href="../index.html#install">Docker image</a> (<code>zxjcarrot/pgvectorfast:{html.escape(version)}-pg18</code>) or build against a non-LTO PostgreSQL installation.</p>
"""
    toc = [
        (2, "quick-install", "Quick Install (Debian 12 / 13)"),
        (2, "signing-keys", "Public Signing Keys"),
        (2, "ubuntu-note", "Ubuntu Note"),
    ]
    return body, toc


def render_doc_page(filename: str, title: str, desc: str, body_html: str,
                    toc: list[tuple[int, str, str]], version: str) -> str:
    doc_nav = "\n".join(
        f'<li><a href="{fname}" class="{"active" if fname == filename else ""}">{html.escape(label)}</a></li>'
        for fname, label, _, _ in DOC_PAGES
    )
    toc_html = "\n".join(
        f'<li class="lvl-{lvl}"><a href="#{slug}">{html.escape(text)}</a></li>'
        for lvl, slug, text in toc[:45]
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)} — pgvectorfast</title>
  <meta name="description" content="{html.escape(desc)}">
  <link rel="icon" type="image/svg+xml" href="../favicon.svg">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="../styles.css">
  <script>
    (function(){{var t=localStorage.getItem('pgvf-theme');if(t==='dark'||(!t&&window.matchMedia('(prefers-color-scheme: dark)').matches))document.documentElement.setAttribute('data-theme','dark');}})();
  </script>
</head>
<body>
  <header class="site-header">
    <div class="container header-inner">
      <a href="../index.html" class="brand">
        {LOGO_SVG}
        <span>pgvectorfast</span>
        <span class="version-pill">v{html.escape(version)}</span>
      </a>
      <nav class="nav-links" aria-label="Primary">
        <a href="../index.html#benchmarks">Benchmarks</a>
        <a href="../index.html#architecture">How It Works</a>
        <a href="../index.html#install">Install</a>
        <a href="benchmarks.html" class="active">Docs</a>
        <a href="../index.html#research">Research</a>
      </nav>
      <div class="header-actions">
        <a class="icon-btn" href="https://github.com/mitdbg/pgvectorfast" target="_blank" rel="noopener">GitHub</a>
        <button class="icon-btn" id="theme-toggle" type="button" aria-label="Toggle color theme">Theme</button>
      </div>
    </div>
  </header>

  <main class="container docs-shell">
    <aside class="docs-sidebar" aria-label="Documentation navigation">
      <div class="docs-nav-title">Documentation</div>
      <ul class="docs-nav-list">
        <li><a href="../index.html">← Overview</a></li>
        {doc_nav}
      </ul>
      <div class="docs-nav-title">On This Page</div>
      <ul class="toc-list">
        {toc_html}
      </ul>
    </aside>
    <article class="prose">
      {body_html}
    </article>
  </main>

  <footer class="site-footer">
    <div class="container footer-inner">
      <div><strong>pgvectorfast v{html.escape(version)}</strong> · MIT Data Systems Group (MIT DBG) · PostgreSQL License</div>
      <div class="footer-links">
        <a href="../index.html">Home</a>
        <a href="https://github.com/mitdbg/pgvectorfast" target="_blank" rel="noopener">GitHub</a>
        <a href="https://hub.docker.com/r/zxjcarrot/pgvectorfast" target="_blank" rel="noopener">Docker Hub</a>
        <a href="https://pgxn.org/dist/pgvectorfast" target="_blank" rel="noopener">PGXN</a>
        <a href="apt.html">APT Repo</a>
      </div>
    </div>
  </footer>
  <script>
    document.getElementById('theme-toggle').addEventListener('click', function() {{
      var dark = document.documentElement.getAttribute('data-theme') === 'dark';
      document.documentElement.setAttribute('data-theme', dark ? 'light' : 'dark');
      localStorage.setItem('pgvf-theme', dark ? 'light' : 'dark');
    }});
  </script>
</body>
</html>
"""


def sync_assets() -> None:
    ASSETS_OUT.mkdir(parents=True, exist_ok=True)
    for asset in (ROOT / "assets").iterdir():
        if asset.suffix in (".png", ".svg"):
            shutil.copy2(asset, ASSETS_OUT / asset.name)


def build_docs(version: str) -> None:
    DOCS_OUT.mkdir(parents=True, exist_ok=True)
    for filename, title, src_md, desc in DOC_PAGES:
        if src_md is not None:
            md_text = (ROOT / src_md).read_text(encoding="utf-8")
            body_html, toc = render_markdown(md_text)
        else:
            body_html, toc = render_apt_body(version)
        page_html = render_doc_page(filename, title, desc, body_html, toc, version)
        (DOCS_OUT / filename).write_text(page_html, encoding="utf-8")


def main() -> None:
    meta = load_meta()
    version = meta["version"]
    data = build_benchmark_data(version)
    sync_assets()
    build_docs(version)
    print(f"Built website for pgvectorfast v{version}: "
          f"inmem max {data['summary']['inmem_max_vs_pgvector']}x, "
          f"oom max {data['summary']['oom_max_vs_pgvector']}x, "
          f"{len(DOC_PAGES)} doc pages")


if __name__ == "__main__":
    main()
