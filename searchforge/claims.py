"""Claims with a verdict and the sentences that prove it: the training and test data of the fact checker, cleaned.

FEVER (228,277 rows, Wikipedia) teaches what a proof is. SciFact (1,109 claims, science) teaches the field and is the test.
Both have their own licence and are never stored in this repository.
"""
import json
import random
import re
import tarfile
import urllib.request
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from .data import data_dir, folds_of, key, near_copies

LABELS = ("supported", "refuted", "no proof")
SUPPORTED, REFUTED, NO_PROOF = range(3)
FEVER = "https://huggingface.co/datasets/copenlu/fever_gold_evidence/resolve/main/train.jsonl"
SCIFACT = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SIGNS = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]", "-LCB-": "{", "-RCB-": "}", "-COLON-": ":", "--": "–"}


@dataclass(frozen=True)
class Row:
    claim: str
    title: str
    sentences: tuple
    proof: frozenset  # positions of the sentences that prove the verdict, empty when the label is NO_PROOF
    label: int
    held_out: bool = False


def tidy(text):
    """FEVER keeps the marks of an old parser: "-LRB- born May 22 , 1986 -RRB-" becomes "(born May 22, 1986)"."""
    text = re.sub(r"`` (.*?) ''", r'"\1"', text).replace("``", '"').replace("''", '"')
    for code, sign in SIGNS.items():
        text = text.replace(code, sign)
    text = re.sub(r"([(\[{]) ", r"\1", text)
    text = re.sub(r" ([)\]},.;:!?%])", r"\1", text)
    return " ".join(re.sub(r" (n't|'(?:s|re|ve|ll|d|m)\b)", r"\1", text).split())


def fetch(name, url):
    file = data_dir() / name
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_name(file.name + ".part")
        urllib.request.urlretrieve(url, part)
        part.replace(file)  # an interrupted download never looks complete
    return file


def lines(file):
    return [json.loads(line) for line in file.open(encoding="utf-8")]


def clean_fever(raw, seed=0, others=4, without_proof=0.2, most=2):
    """(rows, what was wrong with the data). `raw` are the rows of the file.

    The file names only the sentences that prove something, but a real document has more. So other known sentences of the same page are
    mixed in, and the model has to find the proof. For a fifth of the claims the proof is left out: same claim, no proof. Otherwise a
    model could guess the verdict from the claim alone.
    """
    rng, audit = random.Random(seed), Counter(rows=len(raw))
    page, proves, labels, sets = defaultdict(dict), defaultdict(set), defaultdict(set), defaultdict(dict)
    names = {"SUPPORTS": SUPPORTED, "REFUTES": REFUTED, "NOT ENOUGH INFO": NO_PROOF}
    for x in raw:
        k, label = key(x["claim"]), names[x["label"]]
        labels[k].add(label)  # before any row is left out: such a row still says what is true
        if label != NO_PROOF:
            proves[k].update((t, int(i)) for t, i, s in x["evidence"])
        found = [(t, int(i)) for t, i, s in x["evidence"] if 4 <= len(s.split()) <= 120]
        if len(found) < max(1, len(x["evidence"])):
            audit["proof is empty, a fragment or a whole page"] += 1
            continue
        if len(k.split()) < 3:
            audit["claim has fewer than three words"] += 1
            continue
        if len({t for t, i in found}) > 1:  # only provable claims have these, so a sentence from a second page would give the answer away
            audit["proof from several pages"] += 1
            continue
        for t, i, s in x["evidence"]:
            page[t][int(i)] = s
        audit["same claim and proof again"] += tuple(found) in sets[k]
        sets[k][tuple(found)] = tidy(x["claim"])
    audit["text with parser marks"] = sum("-LRB-" in s or "``" in s or "-LSB-" in s for p in page.values() for s in p.values())
    audit["different sentences"] = sum(map(len, page.values()))

    def row(claim, title, chosen, proof, label):
        chosen = sorted(chosen)
        return Row(claim, tidy(title.replace("_", " ")), tuple(tidy(page[t][i]) for t, i in chosen),
                   frozenset(n for n, c in enumerate(chosen) if c in proof), label, zlib.crc32(title.encode()) % 20 == 0)

    out = []
    for k, found in sets.items():
        if len(labels[k]) > 1:
            audit["claims with more than one label"] += 1
            continue
        label = next(iter(labels[k]))
        for proof in rng.sample(list(found), min(most, len(found))):
            title = proof[0][0]
            rest = [(title, i) for i in page[title] if (title, i) not in proves[k] and (title, i) not in proof]
            # drawn without looking at the label, so that the number of sentences says little. A small hint remains: pages of claims without proof have fewer known sentences
            wanted = rng.randint(1, others + 1)
            more = rng.sample(rest, min(len(rest), max(0, wanted - len(proof))))
            out.append(row(found[proof], title, [*proof, *more], set(proof) if label != NO_PROOF else set(), label))
        # shortcut: another sentence of the page can prove the claim too. Many shared words are the warning sign that is checked here
        words = set(k.split())
        rest = [c for c in rest if len(words & set(key(page[c[0]][c[1]]).split())) < 0.5 * len(words)]
        if label != NO_PROOF and rest and rng.random() < without_proof:
            out.append(row(found[proof], title, rng.sample(rest, min(len(rest), wanted)), set(), NO_PROOF))
    held = {key(r.claim) for r in out if r.held_out}  # a claim can have proofs on two pages: no page and no claim may be on both sides
    out = [r for r in out if r.held_out or key(r.claim) not in held]
    audit["rows kept"] = len(out)
    return out, dict(audit)


@dataclass(frozen=True)
class Claim:
    id: str
    text: str
    cited: tuple       # papers that the annotators read for this claim
    verdict: int
    proof: dict        # paper -> [sets of sentences, each set is enough on its own]
    fold: int = 0


def load_scifact(folds=5):
    """(papers {id: (title, sentences)}, claims for training, claims for the test, what was wrong).

    The 300 test claims are the ones that SciFact calls dev, because the labels of its test part are secret. They are also the test
    claims of the search. Training claims that are near copies of a test claim or about the same paper are left out: they are often the
    same claim in other words, or its opposite. Claims that share a paper or many words are always in the same fold.
    """
    with tarfile.open(fetch("scifact_labels/data.tar.gz", SCIFACT)) as tar:
        read = lambda name: [json.loads(line) for line in tar.extractfile(f"data/{name}.jsonl")]
        papers = {str(p["doc_id"]): (p["title"], tuple(" ".join(s.split()) for s in p["abstract"])) for p in read("corpus")}
        parts = [[as_claim(x) for x in read(name)] for name in ("claims_train", "claims_dev")]
    train, test = parts
    copies = near_copies([c.text for c in train], [c.text for c in test])
    read = {p for c in test for p in c.cited}
    kept = [c for i, c in enumerate(train) if i not in copies and not read & {*c.cited}]
    where = folds_of([c.text for c in kept], [c.cited for c in kept], folds)
    audit = {"claims in the training part": len(train), "near copies of a test claim, left out": len(copies), "test claims": len(test),
             "claims about a paper of a test claim, left out too": len(train) - len(copies) - len(kept),
             "claims per fold": [where.count(f) for f in range(folds)]}
    return papers, [replace(c, fold=f) for c, f in zip(kept, where)], test, audit


def as_claim(x):
    proof = {paper: [frozenset(s["sentences"]) for s in sets] for paper, sets in x["evidence"].items()}
    kinds = {s["label"] for sets in x["evidence"].values() for s in sets}
    assert len(kinds) < 2, "a claim that is supported and refuted at once"
    verdict = NO_PROOF if not kinds else SUPPORTED if kinds == {"SUPPORT"} else REFUTED
    return Claim(str(x["id"]), x["claim"], tuple(dict.fromkeys(map(str, x["cited_doc_ids"]))), verdict, proof)


def scifact_row(claim, paper, papers):
    title, sentences = papers[paper]
    proof = frozenset().union(*claim.proof.get(paper, []))
    return Row(claim.text, title, sentences, proof, claim.verdict if proof else NO_PROOF)
