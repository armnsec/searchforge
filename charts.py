"""Draw the two figures of the README from the files in results/."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, SOFT, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})
LABEL = {"bm25": "keywords (BM25)", "vectors, base": "vectors, base model", "hybrid, base": "keywords + base vectors", "vectors, fine-tuned": "vectors, fine-tuned here",
         "hybrid, fine-tuned": "keywords + fine-tuned vectors", "hybrid, fine-tuned + reranker": "... + reranker",
         "hybrid, fine-tuned, default settings": "keywords + fine-tuned, untuned settings"}
PUBLISHED = {"bm25": 0.665, "vectors, base": 0.645}  # BEIR paper; official MTEB results for all-MiniLM-L6-v2


def quality(r):
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    rng, names = np.random.default_rng(0), list(r["results"])
    for y, name in enumerate(names):
        v = np.array(r["per_claim_ndcg@10"][name])
        lo, hi = np.percentile(v[rng.integers(0, len(v), (10_000, len(v)))].mean(1), [2.5, 97.5])
        ax.plot([lo, hi], [y, y], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(v.mean(), y, "o", ms=9, color=BLUE, mec="white", mew=2)
        ax.text(hi + 0.004, y, f"{v.mean():.3f}", va="center")
        if name in PUBLISHED:
            ax.plot(PUBLISHED[name], y, "|", ms=20, mew=2, color=ORANGE)
    ax.plot([], [], "o", color=BLUE, label="this code, with 95 % interval")
    ax.plot([], [], "|", ms=12, mew=2, color=ORANGE, ls="none", label="published result for the same method")
    ax.set_yticks(range(len(names)), [LABEL.get(n, n) for n in names])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=0)
    ax.set_xlabel("nDCG@10 on 300 test claims")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncols=2, frameon=False)
    fig.savefig("results/quality.png", dpi=180, facecolor="white")


def index(r):
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    h = r["hnsw"]
    ax.plot([v["ms_median"] for v in h.values()], [100 * v["recall@10"] for v in h.values()], "o-", color=BLUE, lw=2, ms=8, mec="white", mew=1.5, label="HNSW graph")
    for ef, v in h.items():
        ax.annotate(f"ef {ef}", (v["ms_median"], 100 * v["recall@10"]), (5, -14), textcoords="offset points", color=SOFT, fontsize=9)
    e = r["exact scan"]
    ax.plot(e["ms_median"], 100 * e["recall@10"], "s", color=ORANGE, ms=9, mec="white", mew=1.5, label="exact scan of every vector")
    pq = {k: v for k, v in r["pq"].items() if isinstance(v, dict)}
    ax.plot([v["ms_median"] for v in pq.values()], [100 * v["recall@10"] for v in pq.values()], "D", color=AQUA, ms=8, mec="white", mew=1.5,
            label=f"{r['pq']['original_bytes'] // r['pq']['bytes_per_vector']}x smaller vectors (PQ)")
    for name, v in pq.items():
        ax.annotate(name, (v["ms_median"], 100 * v["recall@10"]), (9, -4), textcoords="offset points", color=SOFT, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 40)  # room for the labels on the right
    ax.set_xticks(ticks := [0.2, 0.5, 1, 2, 5, 10, 20], [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("milliseconds per query (median, log scale)")
    ax.set_ylabel("% of the true 10 nearest found")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, frameon=False)
    fig.savefig("results/index.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    quality(json.loads(Path("results/quality.json").read_text(encoding="utf-8")))
    if Path("results/index.json").exists():
        index(json.loads(Path("results/index.json").read_text(encoding="utf-8")))
