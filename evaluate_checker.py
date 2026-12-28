"""How often is the fact checker right? Measured on 300 claims that were used for no training and no setting.

The test was run twice. The first version found the proof sentences worse than counting shared words does on unseen Wikipedia pages, so the
way a sentence gets its number and the training were changed. No limit and no epoch was chosen on the test.

    python evaluate_checker.py      # writes results/checker.json; the answers of the model are cached in data/
"""
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from searchforge.claims import LABELS, NO_PROOF, load_scifact
from searchforge.data import data_dir
from searchforge.ranking import paired_bootstrap
from searchforge.verdict import Checker, decide, judge, proof_sentences, split_sentences
from train_checker import OUT, scores, search_results, shared_words


def share(values):
    """Mean with a 95 % interval, resampling the values (claims or papers)."""
    values = np.asarray(values, float)
    r = paired_bootstrap(np.zeros(len(values)), values)
    return {"k": int(values.sum()), "n": len(values), "share": r["diff"], "ci95": r["ci95"]}


def answers(checker, pairs, name):
    """[(chances, marks)] for [(claim, title, sentences)]"""
    key = hashlib.sha256(OUT.read_bytes() + json.dumps(pairs).encode()).hexdigest()[:20]
    file = data_dir() / f"answers_{name}_{key}.json"
    if not file.exists():
        found = judge(checker.net, checker.reader, pairs)
        file.write_text(json.dumps([[c.tolist(), m.tolist()] for c, m in found]))
    return [(np.array(c), np.array(m)) for c, m in json.loads(file.read_text())]


def f1(right, said, there):
    return {"precision": right / max(1, said), "recall": right / there, "f1": 2 * right / (said + there)}


def official(claims, found, answers, checker):
    """The four measures of the SciFact paper: whole papers and single sentences, with and without the proof."""
    n = Counter()
    for c in claims:
        n["papers there"] += len(c.proof)
        n["sentences there"] += sum(len(s) for sets in c.proof.values() for s in sets)
        for p in found[c.id]:
            chances, marks = answers[c.id, p]
            verdict, _ = decide([chances], checker.limit)
            if verdict == NO_PROOF:
                continue
            named, sets = set(proof_sentences(marks, checker.mark_limit)), c.proof.get(p, [])
            complete = [s for s in sets if s <= named]
            correct = len(named & frozenset().union(*complete))  # a sentence counts only when its whole set was named
            n["papers said"] += 1
            n["sentences said"] += len(named)
            n["papers, verdict"] += bool(sets) and verdict == c.verdict
            n["papers, verdict and proof"] += bool(complete) and verdict == c.verdict
            n["sentences, proof"] += correct
            n["sentences, proof and verdict"] += correct * (verdict == c.verdict)
    return {f"{a}, {b}": f1(n[f"{a}, {b}"], n[f"{a} said"], n[f"{a} there"]) for a, b in (
        ("papers", "verdict"), ("papers", "verdict and proof"), ("sentences", "proof"), ("sentences", "proof and verdict"))}


def main():
    papers, train, test, _ = load_scifact()
    checker = Checker(device="cuda" if torch.cuda.is_available() else "cpu")
    found = search_results(test)
    gold = [c.verdict for c in test]
    out = {"claims": len(test), "verdicts": dict(Counter(LABELS[v] for v in gold)), "limit": checker.limit, "mark_limit": checker.mark_limit}

    pairs = [(c, p) for c in test for p in dict.fromkeys([*found[c.id], *c.cited])]
    said = dict(zip([(c.id, p) for c, p in pairs], answers(checker, [(c.text, *papers[p]) for c, p in pairs], "test")))
    decided = [decide([said[c.id, p][0] for p in found[c.id]], checker.limit) for c in test]
    verdicts = [v for v, _ in decided]

    def proved(c, verdict, place):
        """The right verdict from a paper that really proves it, and one complete set of proof sentences was named."""
        if verdict != c.verdict:
            return False
        p = found[c.id][place]
        return any(s <= set(proof_sentences(said[c.id, p][1], checker.mark_limit)) for s in c.proof.get(p, []))
    right = [g == v for g, v in zip(gold, verdicts)]
    out["whole way"] = {**scores(gold, verdicts), "right": share(right), "claims with a proof: right verdict and right proof": share([proved(c, *d) for c, d in zip(test, decided) if c.proof]),
                        "right when it says supported or refuted": share([r for r, v in zip(right, verdicts) if v != NO_PROOF]),
                        "table": {LABELS[g]: {LABELS[v]: Counter(zip(gold, verdicts))[g, v] for v in range(3)} for g in range(3)}}

    words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    guess = LogisticRegression(max_iter=1000, class_weight="balanced").fit(words.fit_transform([c.text for c in train]), [c.verdict for c in train])
    only_claim = guess.predict(words.transform([c.text for c in test])).tolist()
    common = Counter(c.verdict for c in train).most_common(1)[0][0]
    out["compare"] = {name: {**scores(gold, v), "right": share(np.array(gold) == np.array(v))} for name, v in (
        ("always the most frequent verdict", [common] * len(test)), ("words of the claim only, no paper", only_claim))}
    out["better than the words of the claim"] = paired_bootstrap(np.array(gold) == np.array(only_claim), right)

    # with the paper in hand: how good is the reading without the search?
    given = [(c, *said[c.id, p], c.proof[p]) for c in test for p in c.proof]
    top = [(frozenset().union(*sets), set(proof_sentences(marks, checker.mark_limit))) for _, _, marks, sets in given]
    counted = {(c.id, p): (chances, shared_words(c.text, papers[p][1])) for c, p in pairs for chances in [said[c.id, p][0]]}  # the same verdicts, simpler marks
    simple = [(g, set(proof_sentences(counted[c.id, p][1], 0))) for (g, _), (c, p) in zip(top, [(c, p) for c in test for p in c.proof])]
    out["right paper given"] = {"papers": len(given), "verdict": share([decide([chances], checker.limit)[0] == c.verdict for c, chances, *_ in given]),
                                "supported or refuted": share([int(chances[:NO_PROOF].argmax()) == c.verdict for c, chances, *_ in given]),
                                **{name: f1(sum(len(g & s) for g, s in named), sum(len(s) for _, s in named), sum(len(g) for g, _ in named))
                                   for name, named in (("sentences", top), ("sentences, the three with most words of the claim", simple))}}
    out["paper that people read and that proves nothing"] = share([decide([said[c.id, p][0]], checker.limit)[0] == NO_PROOF for c in test for p in c.cited if p not in c.proof])
    out["paper found by the search"] = share([bool(set(found[c.id]) & c.proof.keys()) for c in test if c.proof])
    out["official SciFact measures"] = official(test, found, said, checker)
    out["official SciFact measures, the three sentences with most words of the claim"] = official(test, found, counted, SimpleNamespace(limit=checker.limit, mark_limit=0))
    rng = np.random.default_rng(0)
    draws = [official([test[i] for i in rng.integers(0, len(test), len(test))], found, said, checker) for _ in range(500)]
    for name, r in out["official SciFact measures"].items():
        r["ci95"] = np.percentile([d[name]["f1"] for d in draws], [2.5, 97.5]).tolist()

    own = answers(checker, [(c.text, papers[p][0], split_sentences(" ".join(papers[p][1]))) for c in test for p in found[c.id]], "own_sentences")
    own = iter(own)
    out["with the sentences of the page"] = {
        "right": share([decide([next(own)[0] for _ in found[c.id]], checker.limit)[0] == c.verdict for c in test]),
        "papers split in the same way": share([split_sentences(" ".join(s)) == list(s) for _, s in papers.values()])}
    out["per_claim"] = {c.id: [LABELS[g], LABELS[v]] for c, g, v in zip(test, gold, verdicts)}
    Path("results/checker.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_claim"}, indent=1))


if __name__ == "__main__":
    main()
