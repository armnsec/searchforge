# SearchForge

[![tests](https://github.com/armnsec/searchforge/actions/workflows/tests.yml/badge.svg)](https://github.com/armnsec/searchforge/actions/workflows/tests.yml)

A small search database that understands both exact words and meaning. It stores documents safely on disk, finds them with
keywords (BM25) and with a neural network (vectors), merges both lists and, if asked, lets a slower and more careful model reorder the best hits.

All algorithms are implemented in this repository with NumPy and PyTorch. No search engine, vector database or training framework is used.
Two public models supply the starting weights.

![The search page](docs/page.png)

| Part | File | What it does |
|---|---|---|
| Keyword index | [bm25.py](searchforge/bm25.py) | BM25 on an inverted index that can also forget documents |
| Vector index | [hnsw.py](searchforge/hnsw.py) | HNSW graph: finds near neighbours without comparing every vector |
| Compression | [pq.py](searchforge/pq.py) | Product quantization: a vector in 48 bytes instead of 1,536 |
| Storage | [log.py](searchforge/log.py) | Write-ahead log with checksums, crash recovery and a lock against a second program |
| Database | [engine.py](searchforge/engine.py) | Inserts, updates, deletes, filters, rank fusion, a small query planner |
| Models | [neural.py](searchforge/neural.py), [train_retriever.py](train_retriever.py) | Encoder, reranker, and LoRA fine-tuning with a contrastive loss |
| Interface | [api.py](searchforge/api.py) | HTTP API and the search page |

## How a search runs

```mermaid
flowchart TD
    Q[Question] --> K[BM25<br>best 100]
    Q --> E[Encoder<br>384 numbers]
    E --> P{How many documents<br>pass the filter?}
    P -->|many| G[HNSW graph]
    P -->|few| S[Compare all of them]
    K --> R[Rank fusion]
    G --> R
    S --> R
    R --> A[Answer with the reasons:<br>keyword rank, vector rank]
    R -.->|only when asked| X[Reranker rereads the best 30]
    X -.-> A
```

## Does it find the right documents?

Measured on [SciFact](https://huggingface.co/datasets/BeIR/scifact): 5,183 scientific abstracts and 300 test claims such as "Vitamin D deficiency
is unrelated to birth weight". The task is to find the papers that prove or disprove the claim. All settings were chosen on training claims.
nDCG@10 is 1 when the right papers are at the top and 0 when they are not among the first ten.

![Search quality](results/quality.png)

| Method | nDCG@10 | Found in the first 10 | Found in the first 100 |
|---|---|---|---|
| Keywords (BM25) | 0.669 | 79.0 % | 89.9 % |
| Vectors, base model | 0.648 | 78.8 % | 92.5 % |
| Keywords + base vectors | **0.704** | 82.7 % | 92.5 % |
| Vectors, fine-tuned here | 0.679 | 81.4 % | **94.3 %** |
| Keywords + fine-tuned vectors | 0.691 | **83.5 %** | **94.3 %** |
| ... + reranker | 0.702 | 83.3 % | **94.3 %** |

Two checks that the measurement itself is right: published values are 0.665 for BM25 ([BEIR paper](https://arxiv.org/abs/2104.08663)) and 0.645 for
the base model ([MTEB results](https://github.com/embeddings-benchmark/results)). This code gets 0.669 and 0.648.

What the numbers say, with 95 % intervals from a paired bootstrap over the claims:

- **Fine-tuning works:** +0.030 for the vectors alone (0.011 to 0.050). It trains 2.8 % of the parameters, for 35 minutes on a laptop CPU.
- **Fusing both lists works** for the base model: 0.704 against 0.669 and 0.648 for its parts.
- **Fine-tuning did not help the combination:** 0.691 against 0.704, a difference of -0.013 (-0.040 to 0.015). A likely reason is a mistake in the setup.
  The same 160 development claims chose the training epoch and afterwards the weight of the keyword list. The tuned vectors look too good on them,
  so keywords got a weight of only 0.1. Separate claims for each decision would avoid this. The table shows the result as it came out, because
  correcting it after seeing the test claims would be cheating.
- **The reranker is not proven** on this data: +0.011 (-0.017 to 0.039).

**Is the answer key right?** Nobody compared every claim with all 5,183 abstracts, so a good paper may simply have no label. For 75 test claims, two AI agents (Claude) judged whether the paper
that keywords + base vectors put first really is evidence for or against the claim. They worked apart and did not see the labels:

| Paper in first place | Both say yes | Both say at least partly | Both say no |
|---|---|---|---|
| Labelled as relevant, 25 claims | 20 | 23 | 2 |
| Not labelled, 50 claims | 4 | 16 | 33 |

So a few of the "wrong" first hits are right, but most are really wrong. The labels were left as they are, because only then the scores can be compared with published ones.
The agents are no scientists, but they agree on 74 of the 75.

## How fast is the index?

Measured on 44,861 sentence vectors (384 numbers each) from the same abstracts, with 300 claims as queries, on a laptop CPU.
"Found" is the share of the true ten nearest neighbours.

![Speed and recall of the index](results/index.png)

| Index | Found | Vectors compared | Median time |
|---|---|---|---|
| Compare everything (NumPy) | 100 % | 44,861 | 7.2 ms |
| HNSW, ef 20 | 95.2 % | 475 | 0.8 ms |
| HNSW, ef 80 | 99.2 % | 1,283 | 2.0 ms |
| HNSW, ef 320 | 99.9 % | 3,947 | 7.5 ms |
| 48-byte codes | 72.9 % | all codes | 22.7 ms |
| 48-byte codes, best 200 checked exactly | 99.9 % | all codes + 200 | 15.1 ms |

- The graph looks at 35 times fewer vectors (ef 80) and is 3.7 times faster. The gap between these two factors is Python: the walk runs in an interpreter,
  while the full scan is one optimised matrix product.
- The codes save memory, not time: 32 times smaller, but NumPy looks them up more slowly than it multiplies full vectors.

**Filters need a planner.** With a strict filter the graph walks past many documents that it may not return. Comparing all allowed documents is then much faster:

| Documents that pass the filter | Graph | Compare all allowed | Planner takes |
|---|---|---|---|
| 22,383 (50 %) | **2.9 ms** | 14.8 ms | graph |
| 11,260 (25 %) | **5.5 ms** | 6.9 ms | graph |
| 4,555 (10 %) | 13.2 ms | **3.0 ms** | compare all |
| 472 (1 %) | 107.9 ms | **0.1 ms** | compare all |

The whole database with 5,183 abstracts: a hybrid search takes 15 ms (median), most of it for turning the question into a vector. A restart takes 0.9 s with a saved
graph and 10 s when everything is rebuilt from the log. It stores 400 documents per second, each one forced to disk, without counting the neural network.

**The reranker costs more than it gives.** Reading the best 30 abstracts takes 825 ms, 56 times as long as the search itself, for a gain that is not proven here.
So the API and the page use it only when asked.

## What happens when the power fails?

Every change is appended to a log and forced to the disk before the call returns. Each record has a checksum.

- A record that was cut off by a crash was never confirmed, so it is dropped at the next start. [A test](tests/test_engine.py) cuts the log at every single
  byte position, once with nothing behind the cut and once with zeros, and checks that no confirmed document is lost.
- Damage in the middle of the log is a broken disk, not a crash. It is reported and nothing is thrown away.
- If the disk is full, the half-written record is removed again, so later records stay readable.
- The saved graph is only a shortcut for a faster start. If it is missing, damaged or belongs to an older log, it is rebuilt.

## Try it

Tested with Python 3.14. The first start downloads about 250 MB (data and models) and computes all vectors, which takes a few minutes.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python demo.py "Does too little vitamin D raise the risk of multiple sclerosis?"
python -m searchforge.api        # search page on http://127.0.0.1:8000, API description on /docs
```

From Python, with any function that turns texts into unit vectors:

```python
from searchforge.engine import SearchEngine
from searchforge.neural import Encoder

db = SearchEngine("my-db", Encoder().encode)
db.upsert([{"id": "a", "text": "Cats sleep up to 16 hours a day.", "meta": {"year": 2021}}])
db.search("how long do felines rest", where={"year": {"gte": 2020}})
```

Repeat the measurements (tests need no download, the rest runs on a CPU):

```bash
python -m pytest             # half a minute
python train_retriever.py    # 40 minutes, writes adapters/retriever.npz
python evaluate.py           # 25 minutes, writes results/quality.json
python bench_index.py        # 15 minutes, writes results/index.json
python charts.py
```

## Limits

- One process, one writer. Python holds the graph and the keyword index in memory, so this is made for up to roughly a hundred thousand documents.
- Every document is forced to disk on its own. That is safe but slow for a bulk import. Grouping records would be the next step.
- Deleted and replaced documents take up space until you call `db.compact()`.
- The database refuses vectors of a different length, but it cannot know that a model of the same size was retrained. Index the documents again after that.
- Compressed vectors are implemented and measured, but the database does not use them yet.
- SciFact is small and covers one field. Results on other texts can differ.
- The API has no login and listens on this computer only.
- Text beyond the first 256 word pieces of a document is not seen by the vector model. Keywords cover the whole text.

SciFact has its own licence. Check it before using `adapters/retriever.npz` commercially, because that file was trained on it.
