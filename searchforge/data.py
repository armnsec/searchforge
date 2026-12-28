"""Download and load SciFact (BEIR format). The data has its own licence and is never stored in this repo."""
import os
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

HF = "https://huggingface.co/datasets/BeIR"
FILES = {
    "scifact_corpus.parquet": f"{HF}/scifact/resolve/main/corpus/corpus-00000-of-00001.parquet",
    "scifact_queries.parquet": f"{HF}/scifact/resolve/main/queries/queries-00000-of-00001.parquet",
    "scifact_train.tsv": f"{HF}/scifact-qrels/resolve/main/train.tsv",
    "scifact_test.tsv": f"{HF}/scifact-qrels/resolve/main/test.tsv",
}


@dataclass
class SciFact:
    ids: list
    titles: list
    abstracts: list
    queries: dict  # query id -> text
    rels: dict     # split -> {query id: {document position: relevance}}

    @property
    def texts(self):
        return [f"{t}. {a}" for t, a in zip(self.titles, self.abstracts)]


def data_dir():
    return Path(os.getenv("SEARCHFORGE_DATA", "data"))


def key(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def runs(text, n=3):
    words = key(text).split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def alike(a, b):
    """Share of the word runs that two claims have in common."""
    return len(a & b) / len(a | b) if a and b else 0.0


def near_copies(train, test):
    """Positions of the training claims that say almost the same as a test claim. They would make every test too easy."""
    known = [(runs(t), runs(t, 1)) for t in test]  # single words too: in a short claim one changed word breaks most runs of three
    return {i for i, t in enumerate(train) if any(alike(runs(t), a) > 0.3 or alike(runs(t, 1), b) > 0.5 for a, b in known)}


def folds_of(claims, papers, folds=5):
    """A fold for every claim. Claims that share a paper or many words are always in the same one."""
    group, seen, texts = list(range(len(claims))), {}, [runs(t) for t in claims]

    def root(i):
        while group[i] != i:
            i = group[i]
        return i
    for i in range(len(claims)):
        for p in papers[i]:
            group[root(i)] = root(seen.setdefault(p, i))
        for j in range(i):
            if alike(texts[i], texts[j]) > 0.3:
                group[root(i)] = root(j)
    size, where = [0] * folds, {}
    for g, n in Counter(root(i) for i in range(len(claims))).most_common():  # the largest group first, always into the smallest fold
        where[g] = size.index(min(size))
        size[where[g]] += n
    return [where[root(i)] for i in range(len(claims))]


def load():
    """Splits: `fit` trains the model, `dev` picks settings, `test` is only used for the final numbers.

    Training claims that nearly repeat a test claim are in none of them.
    """
    root = data_dir()
    root.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        if not (root / name).exists():
            tmp = root / (name + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(root / name)  # an interrupted download never looks complete
    corpus = pd.read_parquet(root / "scifact_corpus.parquet")
    ids = corpus["_id"].astype(str).tolist()
    position = {d: i for i, d in enumerate(ids)}
    q = pd.read_parquet(root / "scifact_queries.parquet")
    rels = {}
    for split in ("train", "test"):
        rels[split] = {}
        for qid, doc, rel in pd.read_csv(root / f"scifact_{split}.tsv", sep="\t").itertuples(index=False):
            if rel > 0:
                rels[split].setdefault(str(qid), {})[position[str(doc)]] = int(rel)
    texts, train = dict(zip(q["_id"].astype(str), q["text"])), rels.pop("train")
    names = sorted(train, key=int)
    copies = near_copies([texts[n] for n in names], [texts[n] for n in rels["test"]])
    names = [n for i, n in enumerate(names) if i not in copies]
    where = folds_of([texts[n] for n in names], [train[n] for n in names])
    rels["dev"] = {n: train[n] for n, f in zip(names, where) if f == 0}
    rels["fit"] = {n: train[n] for n, f in zip(names, where) if f != 0}
    return SciFact(ids, corpus["title"].fillna("").tolist(), corpus["text"].fillna("").tolist(),
                   texts, rels)
