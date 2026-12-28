"""The fact checker: reads a claim and a paper, says whether the paper proves or disproves it, and marks the sentences that do."""
import os
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .claims import LABELS, NO_PROOF, key
from .neural import merge_lora

os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")  # else transformers downloads BiomedBERT a second time in another format
LIMIT = 512  # word pieces that the network can read at once
CLAIM = 126  # of these for the claim
PAPERS = 10  # papers that the search hands over for each claim
HEADS = "verdict.weight", "verdict.bias", "mark.weight", "mark.bias"


@dataclass
class Window:
    ids: list
    claim_length: int
    spans: list      # where each sentence starts and ends, with the separator behind it
    sentences: list  # which sentence of the paper each span belongs to


class Reader:
    """Turns a claim and a paper into the numbers that the network reads: [CLS] claim [SEP] title [SEP] sentence [SEP] sentence [SEP]"""

    def __init__(self, base):
        self.tok = AutoTokenizer.from_pretrained(base)
        self.ids = lru_cache(300_000)(lambda text: self.tok(text, add_special_tokens=False, truncation=True, max_length=LIMIT, verbose=False)["input_ids"])

    def pieces(self, text, most):
        return self.ids(text)[:most] + [self.tok.sep_token_id]

    def windows(self, claim, title, sentences):
        """A paper that is too long becomes several windows. Every sentence is in exactly one of them."""
        first = [self.tok.cls_token_id] + self.pieces(claim, CLAIM)
        head = first + self.pieces(title, 63)
        out = [Window(list(head), len(first), [], [])]
        for n, sentence in enumerate(sentences):
            ids = self.pieces(sentence, LIMIT - len(head) - 1)
            if len(out[-1].ids) + len(ids) > LIMIT:
                out.append(Window(list(head), len(first), [], []))
            out[-1].spans.append((len(out[-1].ids), len(out[-1].ids) + len(ids)))
            out[-1].ids += ids
            out[-1].sentences.append(n)
        return out


def pad(windows, device):
    ids = torch.zeros(len(windows), max(len(w.ids) for w in windows), dtype=torch.long)
    kinds, there = torch.zeros_like(ids), torch.zeros_like(ids)
    for row, w in enumerate(windows):
        ids[row, :len(w.ids)] = torch.tensor(w.ids)
        kinds[row, w.claim_length:len(w.ids)] = 1
        there[row, :len(w.ids)] = 1
    return {"input_ids": ids.to(device), "token_type_ids": kinds.to(device), "attention_mask": there.to(device)}


def batches(windows, tokens):
    """Windows of similar length together, about `tokens` word pieces in each batch. Returns lists of positions."""
    out = [[]]
    for i in sorted(range(len(windows)), key=lambda i: len(windows[i].ids)):
        if out[-1] and (len(out[-1]) + 1) * len(windows[i].ids) > tokens:
            out.append([])
        out[-1].append(i)
    return out if out[0] else []


class Net(nn.Module):
    """A BERT with two small heads: one verdict for the window, one yes or no for each sentence."""

    def __init__(self, base):
        super().__init__()
        self.body = AutoModel.from_pretrained(base, add_pooling_layer=False)
        self.verdict = nn.Linear(self.body.config.hidden_size, 3)
        self.mark = nn.Linear(self.body.config.hidden_size, 1)

    def forward(self, windows):
        """Three numbers for each window, and one list with a number for every sentence of all windows."""
        hidden = self.body(**pad(windows, self.verdict.weight.device)).last_hidden_state
        rows, starts, ends = torch.tensor([(row, *span) for row, w in enumerate(windows) for span in w.spans], device=hidden.device, dtype=torch.long).reshape(-1, 3).T
        # the mean over all words of the sentence. The separators of a window all end as the same vector in BiomedBERT, nothing can be learned from them
        total = F.pad(self.mark(hidden).squeeze(-1).float().cumsum(1), (1, 0))
        return self.verdict(hidden[:, 0]).float(), (total[rows, ends] - total[rows, starts]) / (ends - starts)


@torch.inference_mode()
def judge(net, reader, pairs, tokens=8192):
    """[(claim, title, sentences)] -> for each pair (chance of supported, refuted, no proof; chance of each sentence to be a proof)."""
    net.eval()
    device = net.verdict.weight.device
    windows, owner = [], []
    for n, pair in enumerate(pairs):
        new = reader.windows(*pair)
        windows += new
        owner += [n] * len(new)
    verdicts, marks = [None] * len(pairs), [np.zeros(len(p[2]), np.float32) for p in pairs]
    for part in batches(windows, tokens):
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            verdict, mark = net([windows[i] for i in part])
        verdict, mark = verdict.softmax(1).cpu().numpy(), iter(mark.sigmoid().tolist())
        for row, i in enumerate(part):
            n = owner[i]
            for sentence in windows[i].sentences:
                marks[n][sentence] = next(mark)
            # of a long paper, the window with the clearest proof decides
            if verdicts[n] is None or verdict[row, NO_PROOF] < verdicts[n][NO_PROOF]:
                verdicts[n] = verdict[row]
    return list(zip(verdicts, marks))


def decide(chances, limit):
    """The paper with the clearest proof decides about the claim. Returns (verdict, position of that paper)."""
    best = int(np.argmin([c[NO_PROOF] for c in chances])) if len(chances) else None
    if best is None or 1 - chances[best][NO_PROOF] < limit:
        return NO_PROOF, None
    return int(np.argmax(chances[best][:NO_PROOF])), best


def proof_sentences(marks, limit, most=3):
    """The sentences above the limit, the clearest first, but always at least one."""
    order = np.argsort(-marks, kind="stable")[:most]
    return [int(i) for n, i in enumerate(order) if n == 0 or marks[i] >= limit]


def split_sentences(text):
    """shortcut: a full stop, a space and a capital letter or digit end a sentence. "Smith et al. (2010)" is cut wrongly, a real splitter would not."""
    return [s for s in re.split(r"(?<=[.!?])(?<!\bvs\.)\s+(?=[A-Z0-9\"(])", text.strip()) if s]


def as_paper(hit):
    """(title, sentences) of a search result. The title is also the start of the text, so that the search can find it."""
    title, text = str(hit["meta"].get("title") or ""), hit["text"]
    return title, split_sentences(text.removeprefix(title + ". "))


class Checker:
    """The trained model with its limits. All three were chosen on training claims."""

    def __init__(self, file="adapters/checker.npz", device="cpu"):
        with np.load(file) as saved:
            base, self.limit, self.mark_limit = str(saved["base"]), float(saved["limit"]), float(saved["mark_limit"])
            self.reader, self.net = Reader(base), Net(base)
            with torch.no_grad():
                for name in HEADS:
                    self.net.get_parameter(name).copy_(torch.from_numpy(saved[name]))
        merge_lora(self.net.body, file)
        self.net.to(device).eval()

    def check(self, claim, papers):
        """papers: [(title, sentences)] -> (verdict, [(verdict, chances, proof sentences)]), one entry for each paper."""
        found = judge(self.net, self.reader, [(claim, *p) for p in papers])
        out = []
        for chances, marks in found:
            verdict, _ = decide([chances], self.limit)
            out.append((verdict, chances, [] if verdict == NO_PROOF or not len(marks) else proof_sentences(marks, self.mark_limit)))
        return decide([c for c, _ in found], self.limit)[0], out

    def check_with_search(self, claim, engine):
        """The whole way: search, read, decide. The papers that prove something come first, the clearest one at the top."""
        if len(key(claim).split()) < 3 or len(self.reader.ids(claim)) > CLAIM:
            raise ValueError("Please state one claim in an English sentence: three words or more, up to about 400 letters.")
        hits = engine.search(claim, PAPERS, rerank_top=0)
        papers = [as_paper(h) for h in hits]
        verdict, found = self.check(claim, papers)
        order = sorted(range(len(hits)), key=lambda i: (found[i][0] == NO_PROOF, found[i][1][NO_PROOF]))
        return {"claim": claim, "verdict": LABELS[verdict], "papers": [
            {"id": hits[i]["id"], "title": papers[i][0], "verdict": LABELS[found[i][0]], "chances": dict(zip(LABELS, map(float, found[i][1]))),
             "sentences": papers[i][1], "proof": sorted(found[i][2])} for i in order]}
