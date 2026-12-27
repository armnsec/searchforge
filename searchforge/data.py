"""Download and load SciFact (BEIR format). The data has its own licence and is never stored in this repo."""
import os
import urllib.request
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
DEV_QUERIES = 160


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


def load():
    """Splits: `fit` trains the model, `dev` picks settings, `test` is only used for the final numbers."""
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
    train = rels.pop("train")
    # every fifth query goes to dev: a fixed rule, so all scripts agree on the split
    dev = sorted(train, key=int)[::len(train) // DEV_QUERIES][:DEV_QUERIES]
    rels["dev"] = {i: train[i] for i in dev}
    rels["fit"] = {i: r for i, r in train.items() if i not in rels["dev"]}
    return SciFact(ids, corpus["title"].fillna("").tolist(), corpus["text"].fillna("").tolist(),
                   dict(zip(q["_id"].astype(str), q["text"])), rels)
