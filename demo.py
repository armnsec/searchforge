"""Ask the database about 5,183 scientific abstracts.

    python demo.py "Does too little vitamin D raise the risk of multiple sclerosis?"

The first start downloads data and models (about 250 MB) and computes all vectors, which takes some minutes.
Afterwards everything comes from the files in db/. The HTTP API (python -m searchforge.api) serves the same database.
"""
import sys

from searchforge.data import load
from searchforge.engine import SearchEngine
from searchforge.neural import Encoder, Reranker


def main():
    question = " ".join(sys.argv[1:]) or "Does too little vitamin D raise the risk of multiple sclerosis?"
    db = SearchEngine("db", Encoder(adapter="adapters/retriever.npz").encode, Reranker().scores)
    data = load()
    missing = [i for i, d in enumerate(data.ids) if d not in db.slot_of]
    for start in range(0, len(missing), 64):  # stored in small steps, so an interrupted start continues here
        db.upsert([{"id": data.ids[i], "text": data.texts[i], "meta": {"title": data.titles[i]}} for i in missing[start:start + 64]])
        print(f"\rindexing {min(start + 64, len(missing))} of {len(missing)}", end="", flush=True)
    if missing:
        db.checkpoint()
        print()
    print(f"\n{question}\n")
    for n, hit in enumerate(db.search(question, k=5, rerank_top=30), 1):
        print(f"{n}. {hit['meta']['title']}\n   keyword rank {hit['keyword_rank'] or '-'}, vector rank {hit['vector_rank'] or '-'}, reranker {hit['rerank_score']:.2f}")
    db.close()


if __name__ == "__main__":
    main()
