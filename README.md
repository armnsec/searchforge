# SearchForge

[![tests](https://github.com/armnsec/searchforge/actions/workflows/tests.yml/badge.svg)](https://github.com/armnsec/searchforge/actions/workflows/tests.yml)

Type a medical claim. SearchForge searches 5,183 scientific abstracts, reads the ten best and answers **supported**, **refuted** or **not enough proof**,
and it shows the sentences that decide. The network that reads was trained for this project on a free graphics card.

Below it is a small search database that understands both exact words and meaning. It stores documents safely on disk, finds them with keywords (BM25) and with a
neural network (vectors), and merges both lists. The search algorithms, the storage, LoRA and the training loops are implemented in this repository with NumPy and PyTorch.
No search engine, no vector database and no ready-made training or LoRA library (such as the Hugging Face Trainer or PEFT) is used. The starting weights of the networks, their code and the tokenizers come from Hugging Face.

![The page: a claim, its verdict and the sentences that prove it](docs/page.png)

The claim here is "Obesity is determined solely by environmental factors". It comes from the test part, the verdict is right, and the network is sure: 98 % for refuted.
[Not every verdict is right](#how-often-is-the-verdict-right).

| Part | File | What it does |
|---|---|---|
| Fact checker | [verdict.py](searchforge/verdict.py), [train_checker.py](train_checker.py) | Reads a claim with a paper, gives a verdict and marks the sentences that prove it |
| Training data | [claims.py](searchforge/claims.py), [data.py](searchforge/data.py) | Cleans 228,277 examples from Wikipedia and 1,109 from science, keeps training and test apart |
| Keyword index | [bm25.py](searchforge/bm25.py) | BM25 on an inverted index that can also forget documents |
| Vector index | [hnsw.py](searchforge/hnsw.py) | HNSW graph: finds near neighbours without comparing every vector |
| Compression | [pq.py](searchforge/pq.py) | Product quantization: a vector in 48 bytes instead of 1,536 |
| Storage | [log.py](searchforge/log.py) | Write-ahead log with checksums, crash recovery and a lock against a second program |
| Database | [engine.py](searchforge/engine.py) | Inserts, updates, deletes, filters, rank fusion, a small query planner |
| Models | [neural.py](searchforge/neural.py), [train_retriever.py](train_retriever.py) | Encoder, reranker, and LoRA fine-tuning with a contrastive loss |
| Interface | [api.py](searchforge/api.py) | HTTP API and the search page |

## How a claim is checked

```mermaid
flowchart LR
    C[Claim] --> S[Search<br>10 best papers]
    S --> N[BiomedBERT reads<br>claim and paper together]
    N --> V[For each paper:<br>supported, refuted, no proof]
    N --> M[For each sentence:<br>is this the proof?]
    V --> D{Is one proof<br>above the limit?}
    D -->|yes| A[Verdict of the paper<br>with the clearest proof]
    D -->|no| X[Not enough proof]
    M --> A
```

The network is [BiomedBERT](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract), which Microsoft trained on medical abstracts. It has 109 million numbers,
and they stay as they are. LoRA adds 2.7 million new ones in small matrices, and only these are trained, together with two small heads: one for the verdict,
one for the sentences.

The limit is low: a paper counts as a proof when supported and refuted together get 20 % or more. This value was chosen on the training claims.

## How often is the verdict right?

Measured on 300 claims that were used for no training and no setting. The claim goes through everything: search, reading, decision.

**The test was run twice.** The first version got 69.0 % of the verdicts right (mean F1 0.604, F1 for refuted 0.302), but it could not find the proof sentences:
on Wikipedia pages it had never seen, it did that worse than simply counting shared words. The reason was a design mistake, see [below](#how-it-finds-the-proof).
So the way a sentence gets its number, the loss and the choice of the training claims were changed. No limit and no round was chosen on the test.

| | Right verdict | Mean F1 of the three verdicts | F1 for refuted |
|---|---|---|---|
| Always the most frequent verdict | 41.3 % (36 to 47) | 0.195 | 0.000 |
| A model that sees only the words of the claim, no paper | 42.3 % (37 to 48) | 0.388 | 0.228 |
| **SearchForge** | **68.3 % (63 to 73)** | **0.649** | **0.468** |

In brackets: 95 % interval. The second row matters: a model can guess from words like "not" or "increases" without reading anything. SearchForge is better by
26.0 points (18.3 to 33.3).

| What people say | It says supported | It says refuted | It says not enough proof |
|---|---|---|---|
| supported | 95 | 18 | 11 |
| refuted | 18 | 29 | 17 |
| no proof | 18 | 13 | 81 |

- When it says supported or refuted, it is right in 64.9 % (58 to 72): supported in 95 of 131 cases (73 %), refuted in 29 of 60 cases (48 %).
- For 51.1 % (44 to 58) of the claims that have a proof, both the verdict and a complete set of proof sentences are right.
- The next numbers are only about the 188 claims that have a proof. The search puts a paper with a proof among the first ten for 96.3 % of them, and the whole way gives
  the right verdict for 66.0 %. With only one such paper to read, without the search, the verdict is right in 61.2 % (55 to 68) of 209 cases.
- The worst mistake is the opposite verdict: 18 supported claims are called refuted, and 18 refuted ones supported. Refuted claims are the hardest, 29 of 64 are found
  (13 in the first version). **So read the marked sentences before you believe a verdict.** That is what they are for.

The four measures of the [SciFact paper](https://arxiv.org/abs/2004.14974). In brackets: 95 % interval of F1.

| | Precision | Recall | F1 |
|---|---|---|---|
| Papers, verdict | 46.8 % | 58.9 % | 52.1 % (46 to 57) |
| Papers, verdict and proof | 42.6 % | 53.6 % | 47.5 % (42 to 53) |
| Sentences, proof | 35.7 % | 52.7 % | 42.6 % (38 to 48) |
| Sentences, proof and verdict | 27.4 % | 40.4 % | 32.7 % (29 to 37) |

With the three sentences that share the most words with the claim instead of the marked ones, the F1 of the last two rows would be 25.8 % and 19.7 %.

These 300 claims are SciFact's public development part. The leaderboard uses another, hidden part. This system was not measured there, so these
numbers cannot be compared directly with the leaderboard.

### How it finds the proof

A sentence gets the mean of the numbers of all its words. The first version read only the separator behind each sentence, as many programs do. In BiomedBERT all
separators of a text end as the same vector, so there was nothing to learn from. The training loss still went down, because the verdicts got better.
That is why the proof is now compared with the simplest rule there is, taking the sentences that share the most words with the claim:

| | Network | Most shared words |
|---|---|---|
| Two to five sentences of an unseen Wikipedia page: the first choice is a proof (a random choice: 35 %) | 93.7 % | 80.4 % |
| Training claims, five parts, settings chosen on the other parts: F1 of the sentences | 0.636 | 0.455 |
| Test claims, right paper given: F1 of the sentences | 0.662 | 0.423 |

The network now beats the simple rule clearly, and for 51.1 % of the claims with a proof both the verdict and the proof are right. In the first version that was 18.6 %.
The share of right verdicts did not get better by this: 69.0 % before, 68.3 % now.

### Was the big network and the Wikipedia training worth it?

Measured on the training claims, each one judged by a model that had not seen it, with settings chosen on the other claims:

| | Right verdict | Mean F1 of the three verdicts | F1 for refuted | F1 of the sentences |
|---|---|---|---|---|
| Small network (MiniLM, 23 million numbers), Wikipedia and science | 66.7 % | 0.644 | 0.530 | 0.554 |
| BiomedBERT, science only | 70.7 % | 0.672 | 0.518 | 0.598 |
| **BiomedBERT, Wikipedia and science, as used here** | 67.5 % | 0.649 | 0.529 | 0.636 |

**For the proof sentences, yes. For the verdicts, no gain could be shown.** The training used here marks the sentences better than the other two.
Compared with science only, the F1 of the sentences is 0.038 higher (+0.006 to +0.070). The mean F1 of the verdicts is 0.023 lower than with science only
(-0.065 to +0.017) and 0.005 higher than with the small network (-0.042 to +0.049). Both can be chance: with 535 claims, a difference below about 0.04 cannot be seen. All intervals are in
[results/comparison.json](results/comparison.json). [compare_trainings.py](compare_trainings.py) computed them from files that are too large for this repository, its first lines say how to make them.

Each training was run once, with one random start. The intervals show the chance in the choice of the claims, not the chance in the training.

## What did it learn from?

| Data | Used for the training | Left out |
|---|---|---|
| [FEVER](https://fever.ai) (228,277 examples from Wikipedia) | 176,470, and 9,642 more from one page in twenty only for checking | 27,326 with a proof from several pages, 828 with a broken proof, all examples of 592 claims that have more than one label (for example refuted and not enough info), 170 repeats and fragments |
| [SciFact](https://github.com/allenai/scifact) (809 training claims) | 535 | 153 that nearly repeat a test claim, 121 more about a paper of a test claim |

The FEVER numbers do not add up, because at most two proofs of a claim are kept, and some examples are added in which the proof was taken out.

- **First Wikipedia, then science.** 535 claims are few, so Wikipedia should first teach what a proof is. That made the marked sentences better.
  For the verdicts no gain could be shown, see above. After each round on Wikipedia the network is judged on pages it has never seen, and the best round is kept.
- **Three settings are chosen on the training claims,** by cross-validation in five parts: the number of rounds on science, the limit for the verdict and the limit for the
  sentences. All other settings, such as the learning rates, are fixed in the code. Claims about the same paper are always in the same part.
- **Refuted claims count double,** because there are fewer than half as many of them as supported ones. And the network learns to mark sentences only in papers that have a proof:
  in science 86 % of all sentences are in papers without one, and "never a proof" was the easy answer. [A training without these two changes](results/checker_training_plain.json) got a mean F1 of 0.652 and 0.512 for refuted.
  In the round that was kept, the F1 of the sentences was 0.629 instead of 0.643 (both with settings chosen on the same claims, so 0.643 is a little higher than in the table above).
  So the two changes made no clear difference.
- **Are the labels right?** Four AI agents judged 340 examples without seeing the labels. They agreed with 88 % of the FEVER labels and 91 % of the SciFact labels.
  So about one label in ten is doubtful, and no model trained on them can be expected to agree with every test label. The labels were not changed.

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
is unrelated to birth weight". The task is to find the papers that SciFact names for the claim: 339 pairs of claim and paper. In 209 of
them the paper proves or disproves the claim, in the other 130 people found no proof in it. All settings were chosen on training claims.
nDCG@10 is 1 when the right papers are at the top and 0 when they are not among the first ten.

![Search quality](results/quality.png)

| Method | nDCG@10 | Found in the first 10 | Found in the first 100 |
|---|---|---|---|
| Keywords (BM25) | 0.665 | 78.7 % | 90.3 % |
| Vectors, base model | 0.648 | 78.8 % | 92.5 % |
| Keywords + base vectors | 0.683 | 81.0 % | 90.3 % |
| Vectors, fine-tuned here | 0.654 | 79.2 % | 93.2 % |
| Keywords + fine-tuned vectors | **0.697** | **83.7 %** | **95.6 %** |
| ... + reranker | 0.683 | 80.0 % | **95.6 %** |

Two checks that the measurement itself is right: published values are 0.665 for BM25 ([BEIR paper](https://arxiv.org/abs/2104.08663)) and 0.645 for
the base model ([MTEB results](https://github.com/embeddings-benchmark/results)). This code gets 0.665 and 0.648.

What the numbers say, with 95 % intervals from a paired bootstrap over the claims:

- **Fusing both lists works.** Keywords + fine-tuned vectors beat keywords alone by 0.032 (0.009 to 0.055) and the vectors alone by 0.044 (0.017 to 0.070).
- **Fine-tuning is not proven to help:** +0.006 for the vectors alone (-0.013 to 0.024) and +0.014 for the combination (-0.006 to 0.034).
  It trains 2.8 % of the parameters, for 16 minutes on a laptop CPU.
- **The reranker does not help** on this data: -0.014 (-0.042 to 0.014).

**An earlier version of this page said that fine-tuning gains 0.030, and that was wrong.** SciFact's own split has training claims that repeat a test claim almost word for word,
and many test claims ask for a paper that was already the right answer to a training claim. The model had seen those pairs. Where the paper was new to it, the gain was -0.001.
Now the 153 training claims that nearly repeat a test claim are left out, claims about the same paper are never on both sides of the training and development split,
and [a test](tests/test_checker.py) checks this. 656 training claims are left. Of these, 524 train the search model and 132 choose the best round. 77 test claims still ask for a paper that one of the 524 is about, because leaving those out too would cost more
training data. The gain is about the same for them (+0.009) and for the other 223 (+0.004).

The page, the API and `demo.py` do not run with the settings of this table. They use the defaults of the code: k1 = 0.9 and b = 0.4 for BM25, and both lists count the same. Nobody tuned these values.
With them, keywords + fine-tuned vectors reach 0.699, and 84.1 % are found in the first 10. That is no real difference to the tuned settings.

**Is the answer key right?** Nobody compared every claim with all 5,183 abstracts, so a good paper may simply have no label. For 75 test claims, two AI agents judged whether the paper
that keywords + base vectors put first in an earlier run really is evidence for or against the claim. They worked apart and did not see the labels:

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
| Compare everything (NumPy) | 100 % | 44,861 | 2.2 ms |
| HNSW, ef 20 | 95.2 % | 475 | 0.4 ms |
| HNSW, ef 80 | 99.2 % | 1,283 | 1.2 ms |
| HNSW, ef 160 | 99.7 % | 2,251 | 2.2 ms |
| HNSW, ef 320 | 99.9 % | 3,947 | 4.1 ms |
| 48-byte codes | 72.9 % | all codes | 9.8 ms |
| 48-byte codes, best 200 checked exactly | 99.9 % | all codes + 200 | 10.1 ms |

- The graph looks at 35 times fewer vectors (ef 80) but is only 1.8 times faster, and at 99.7 % it is not faster at all. So the database, which asks with ef 200 or more,
  saves no time with it as long as there is no filter, and for the 5,183 abstracts of the page it is not needed. The walk runs in the Python interpreter, while the full scan is one
  optimised matrix product. An earlier version of this page said 3.7 times. That was unfair: the full scan sorted all 44,861 results instead of picking the best ten.
- The codes save memory, not time: 32 times smaller, but NumPy looks them up more slowly than it multiplies full vectors. To check the best 200 exactly, the full vectors are still
  needed, in memory as measured here or on disk.

**Filters need a planner.** With a strict filter the graph walks past many documents that it may not return. Comparing all allowed documents is then much faster.
Measured with the settings that the database always uses (best 100, ef 200 or more):

| Documents that pass the filter | Graph | Compare all allowed | Planner takes |
|---|---|---|---|
| 40,469 (90 %) | **3.3 ms** | 17.2 ms | graph |
| 22,531 (50 %) | **5.0 ms** | 10.5 ms | graph |
| 11,123 (25 %) | 9.4 ms | **5.1 ms** | compare all |
| 4,558 (10 %) | 19.5 ms | **1.9 ms** | compare all |
| 424 (1 %) | 114.3 ms | **0.1 ms** | compare all |

Comparing 40,469 chosen vectors takes longer than comparing all 44,861, because the chosen ones have to be copied together first.

The whole database with 5,183 abstracts: a hybrid search takes 10 ms (median), most of it for turning the question into a vector. A restart takes 0.8 s with a saved
graph and 11 s when everything is rebuilt from the log. It stores 400 documents per second, each one forced to disk, without counting the neural network.

**The reranker costs more than it gives.** Reading the best 30 abstracts takes 715 ms, 74 times as long as the search itself, and the results do not get better here.
So it is used only when asked.

## What happens when the power fails?

Every change is appended to a log and forced to the disk before the call returns. Each record has a checksum.

- A record that was cut off by a crash was never confirmed, so it is dropped at the next start. [A test](tests/test_engine.py) cuts the log at every single
  byte position, once with nothing behind the cut and once with zeros, and checks that no confirmed document is lost.
- Damage in the middle of the log is a broken disk, not a crash. It is reported and nothing is thrown away.
- If the disk is full, the half-written record is removed again, so later records stay readable.
- The saved graph is only a shortcut for a faster start. If it is missing, damaged or does not hold the vectors of this log, it is rebuilt.
- If a change is interrupted in a running Python session, for example with Ctrl-C, memory and disk may differ. The database then refuses to go on until it is opened again. Nothing that was confirmed is lost.
- What cannot be read back from disk, such as NaN in the metadata, is refused before it is written.

## Try it

Tested with Python 3.14. The first start of `demo.py` downloads about 540 MB (data and models, most of it BiomedBERT) and computes all vectors, which takes a few minutes.
Run it before the page: the page uses the same database and downloads 90 MB more. A check takes about 4 seconds on a laptop CPU.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python demo.py "Obesity is determined solely by environmental factors"   # run this first, it fills the database
python -m searchforge.api        # then the page on http://127.0.0.1:8000, API description on /docs
```

From Python, with any function that turns texts into unit vectors:

```python
from searchforge.engine import SearchEngine
from searchforge.neural import Encoder

db = SearchEngine("my-db", Encoder().encode)
db.upsert([{"id": "a", "text": "Cats sleep up to 16 hours a day.", "meta": {"year": 2021}}])
db.search("how long do felines rest", where={"year": {"gte": 2020}})
```

Repeat the measurements. The tests need no download. `train_checker.py` needs a graphics card, which the PyTorch installed above does not support:
run [train_on_colab.ipynb](train_on_colab.ipynb) on a free one instead.

```bash
python -m pytest             # one minute
python train_checker.py      # 83 minutes on a T4, writes adapters/checker.npz
python evaluate_checker.py   # writes results/checker.json
python train_retriever.py    # 16 minutes, writes adapters/retriever.npz
python evaluate.py           # 25 minutes, writes results/quality.json
python bench_index.py        # 15 minutes, writes results/index.json
python charts.py
```

## Limits

- **This is not medical advice.** The checker knows 5,183 abstracts and nothing else. "Not enough proof" means: not in these papers.
- It reads abstracts, not whole papers, and one sentence can be true for mice and wrong for people.
- The training treats papers that nobody labelled as "no proof". A few of them do prove the claim, so a few of the training answers are wrong.
- It is not careful enough: for 31 of the 112 test claims without a labelled proof it still says supported or refuted.
- A claim and its opposite can get the same verdict. "ALDH1 expression is associated with better breast cancer outcomes" and "... with poorer prognosis in breast cancer"
  are both called supported, and only the second one is.
- Sentences are cut at full stops with a simple rule. 89.1 % of the abstracts are cut exactly as in the data set.
- It expects one claim in English, up to about 400 letters.
- One process, one writer. Python holds the graph and the keyword index in memory, so this is made for up to roughly a hundred thousand documents.
- Every document is forced to disk on its own. That is safe but slow for a bulk import. Grouping records would be the next step.
- Deleted and replaced documents take up space until you call `db.compact()`.
- The database refuses vectors of a different length, but it cannot know that a model of the same size was retrained. Index the documents again after that.
- Compressed vectors are implemented and measured, but the database does not use them yet.
- SciFact is small and covers one field. Results on other texts can differ.
- The API has no login and listens on this computer only.
- Text beyond the first 256 word pieces of a document is not seen by the vector model. Keywords cover the whole text.
- Keyword search knows only the letters a to z and digits. It finds nothing in Hindi or Russian text, and "café" is stored as "caf".

## Licences of the data

SciFact is CC BY-NC 2.0, so `adapters/checker.npz` and `adapters/retriever.npz`, which were trained on it, are not for commercial use. FEVER is CC BY-SA 3.0 and GPL-3.0,
BiomedBERT is MIT. The data sets are downloaded when needed and are not part of this repository.
