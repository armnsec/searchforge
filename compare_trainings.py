"""Are the differences between the trainings larger than chance?

    python compare_trainings.py     # writes results/comparison.json

Needs three files that are too large for the repository: train_checker.py writes results/folds_final.json, and
train_checker.py --compare writes folds_science_only.json and folds_small_network.json.

Every claim is judged by a model that did not learn from it, with settings chosen on the other parts. The intervals come from
drawing the claims again 1,000 times. Each training was run once, so they do not show how much a second training would differ.
"""
import json
from pathlib import Path

import numpy as np

from searchforge.claims import load_scifact
from searchforge.verdict import proof_sentences
from train_checker import FOLDS, best_epoch, choose, proven, scores, verdicts

NAMES = "final", "science_only", "small_network"


def answers_outside(claims, epochs):
    """For each claim: the verdict, and how many sentences are (marked and proof, marked + proof)"""
    found, said, marked = {c.id: list(epochs[0][c.id]) for c in claims}, {}, {}
    for fold in range(FOLDS):
        table = [choose([c for c in claims if c.fold != fold], found, a) for a in epochs]
        best, part = best_epoch(table), [c for c in claims if c.fold == fold]
        said.update(zip([c.id for c in part], verdicts(part, found, epochs[best], table[best]["limit"])))
        for c in part:
            pairs = [(gold, set(proof_sentences(m, table[best]["mark_limit"]))) for gold, m in proven([c], found, lambda c, p: epochs[best][c.id][p][1])]
            marked[c.id] = sum(len(g & s) for g, s in pairs), sum(len(g) + len(s) for g, s in pairs)
    return np.array([said[c.id] for c in claims]), np.array([marked[c.id] for c in claims])


def measures(gold, said, marked):
    return {**scores(gold.tolist(), said.tolist()), "sentence_f1": 2 * marked[:, 0].sum() / max(1, marked[:, 1].sum())}


def compare(claims, runs, draws=1000):
    """{name: its measures, and how much better the first run is, with 95 % intervals}"""
    gold, rng = np.array([c.verdict for c in claims]), np.random.default_rng(0)
    picks = [np.arange(len(claims)), *rng.integers(0, len(claims), (draws, len(claims)))]
    table = {name: [measures(gold[i], said[i], marked[i]) for i in picks] for name, (said, marked) in ((n, answers_outside(claims, e)) for n, e in runs.items())}
    first, out = next(iter(table.values())), {}
    for name, rows in table.items():
        better = {k: [a[k] - b[k] for a, b in zip(first, rows)] for k in rows[0]}
        out[name] = {k: {"value": float(rows[0][k]), "first is better by": float(d[0]), "ci95": np.percentile(d[1:], [2.5, 97.5]).tolist()} for k, d in better.items()}
    return out


def main():
    _, claims, _, _ = load_scifact(FOLDS)
    # JSON knows only text as a key
    ids, number = {str(c.id): c.id for c in claims}, type(next(iter(claims[0].cited)))
    runs = {name: [{ids[c]: {number(p): tuple(map(np.array, pair)) for p, pair in papers.items()} for c, papers in epoch.items()}
                   for epoch in json.loads(Path("results", f"folds_{name}.json").read_text())] for name in NAMES}
    out = compare(claims, runs)
    Path("results/comparison.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for name, row in out.items():
        print(name, "|", ", ".join(f"{k} {v['value']:.3f} ({v['first is better by']:+.3f}, {v['ci95'][0]:+.3f} to {v['ci95'][1]:+.3f})" for k, v in row.items()))


if __name__ == "__main__":
    main()
