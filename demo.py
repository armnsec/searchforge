"""Check a claim against 5,183 scientific abstracts.

    python demo.py "Obesity is determined solely by environmental factors"

The first start downloads data and models (about 540 MB) and computes all vectors, which takes some minutes.
Afterwards everything comes from the files in db/. The HTTP API (python -m searchforge.api) serves the same database.
"""
import sys

from searchforge.data import load
from searchforge.engine import SearchEngine
from searchforge.neural import Encoder
from searchforge.verdict import Checker


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # titles contain Greek letters, which Windows cannot write to a file otherwise
    claim = " ".join(sys.argv[1:]) or "Obesity is determined solely by environmental factors"
    db = SearchEngine("db", Encoder(adapter="adapters/retriever.npz").encode)
    data = load()
    missing = [i for i, d in enumerate(data.ids) if d not in db.slot_of]
    for start in range(0, len(missing), 64):  # stored in small steps, so an interrupted start continues here
        db.upsert([{"id": data.ids[i], "text": data.texts[i], "meta": {"title": data.titles[i]}} for i in missing[start:start + 64]])
        print(f"\rindexing {min(start + 64, len(missing))} of {len(missing)}", end="", flush=True)
    if missing:
        db.checkpoint()
        print()
    answer = Checker().check_with_search(claim, db)
    print(f"\n{claim}\n-> {answer['verdict']}\n")
    for paper in answer["papers"]:
        if paper["proof"]:
            print(f"{paper['title']}\n   {paper['verdict']}")
            print("".join(f"   > {paper['sentences'][n]}\n" for n in paper["proof"]))
    db.close()


if __name__ == "__main__":
    main()
