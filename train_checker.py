"""Train the fact checker: first on Wikipedia (FEVER), then on scientific papers (SciFact).

The number of rounds on science and both limits are chosen on the training claims of SciFact: they are split into five parts,
and every part is judged by a model that did not see it. The 300 test claims are used here only to leave out training claims that are too close to them.

    python train_checker.py                 # needs a graphics card, see train_on_colab.ipynb. Writes adapters/checker.npz
    python train_checker.py --compare       # the same with less data and with a smaller network, only for the README
"""
import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from searchforge.bm25 import BM25
from searchforge.claims import FEVER, NO_PROOF, REFUTED, Row, clean_fever, fetch, lines, load_scifact, scifact_row
from searchforge.data import data_dir, key, load
from searchforge.neural import RERANKER, Encoder, add_lora, save_lora
from searchforge.ranking import top_k, weighted_rrf
from searchforge.verdict import HEADS, PAPERS, Net, Reader, batches, decide, judge, proof_sentences

BASE = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
FOLDS, WRONG_PAPERS = 5, 4  # how many wrong papers from the search are shown per claim and epoch
FEVER_EPOCHS, SCIFACT_EPOCHS = 3, 8
LABEL_WEIGHTS = 1., 2., 1.  # refuted claims are less than half as frequent as supported ones in both data sets
RETRIEVER, OUT = "adapters/retriever.npz", Path("adapters/checker.npz")


def search_results(claims, top=PAPERS):
    """{claim id: the papers that the search of the page finds}. It runs with the same settings: k1 0.9, b 0.4, both lists count the same."""
    file = data_dir() / f"found_{hashlib.sha256(Path(RETRIEVER).read_bytes()).hexdigest()[:12]}.json"
    saved = json.loads(file.read_text()) if file.exists() else {}
    if not {c.id for c in claims} <= saved.keys():
        data, words, encoder = load(), BM25(), Encoder(RETRIEVER)
        for i, text in enumerate(data.texts):
            words.add(i, text)
        vectors = encoder.encode_cached(data.texts)
        for c, v in zip(claims, encoder.encode([c.text for c in claims])):
            both = [s for _, s in words.search(c.text, 100)], top_k(vectors @ v, 100).tolist()
            saved[c.id] = [data.ids[i] for i in weighted_rrf(both, (0.5, 0.5))[:50]]
        file.write_text(json.dumps(saved))
    return {c.id: saved[c.id][:top] for c in claims}


def windows_with_answers(reader, rows):
    """[(window, verdict, 1 for every sentence that is a proof)]"""
    out = []
    for r in rows:
        for w in reader.windows(r.claim, r.title, r.sentences):
            proof = [float(n in r.proof) for n in w.sentences]
            out.append((w, r.label if any(proof) else NO_PROOF, proof))  # a part of a long paper without the proof proves nothing
    return out


def state(net):
    return {n: p.detach().clone() for n, p in net.named_parameters() if p.requires_grad}


def restore(net, saved):
    with torch.no_grad():
        for n, p in net.named_parameters():
            if n in saved:
                p.copy_(saved[n])


def fit(net, reader, epochs, rate, after_epoch, seed, tokens=4096):
    """`epochs` is one list of rows for each epoch. `after_epoch(number)` is called after each of them and stops the training by returning True."""
    torch.manual_seed(seed)
    rng, device = random.Random(seed), net.verdict.weight.device
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer, scaler = torch.optim.AdamW(params, rate, weight_decay=0.01), torch.amp.GradScaler(enabled=device.type == "cuda")
    plan = []
    for rows in epochs:
        examples = windows_with_answers(reader, rows)
        rng.shuffle(examples)  # so that windows of the same length do not always meet in one batch
        parts = batches([w for w, *_ in examples], tokens)
        rng.shuffle(parts)
        plan.append([[examples[i] for i in part] for part in parts])
    total, step = sum(map(len, plan)), 0
    for number, parts in enumerate(plan):
        net.train()
        losses, start = [], time.time()
        for part in parts:
            step += 1
            for group in optimizer.param_groups:  # up in the first tenth of the steps, then down to zero
                group["lr"] = rate * min(step / (0.1 * total), (total - step + 1) / (0.9 * total))
            with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
                verdict, mark = net([w for w, *_ in part])
            judged = F.cross_entropy(verdict, torch.tensor([label for _, label, _ in part], device=device), torch.tensor(LABEL_WEIGHTS, device=device))
            # only sentences next to a proof count. In science 87 % of them are in windows without one, and "never a proof" was the easy answer
            there = torch.tensor([float(any(proof)) for *_, proof in part for _ in proof], device=device)
            marked = F.binary_cross_entropy_with_logits(mark, torch.tensor([p for *_, proof in part for p in proof], device=device), there, reduction="sum") / there.sum().clamp(min=1)
            optimizer.zero_grad()
            scaler.scale(judged + marked).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(torch.stack([judged, marked]).detach())
        judged, marked = torch.stack(losses).mean(0).tolist()
        print(f"   epoch {number + 1}: loss of the verdicts {judged:.4f}, of the sentences {marked:.4f}, {len(parts)} steps, {time.time() - start:.0f} s", flush=True)
        if after_epoch(number):
            return


def scores(gold, said):
    """Share of right answers, and the mean F1 of the three verdicts, so that a rare verdict counts as much as a frequent one."""
    n = Counter(zip(gold, said))
    f1 = [2 * n[v, v] / max(1, sum(c for (g, s), c in n.items() if g == v) + sum(c for (g, s), c in n.items() if s == v)) for v in range(3)]
    return {"right": float(np.mean(np.array(gold) == np.array(said))), "f1": float(np.mean(f1)), "refuted_f1": float(f1[REFUTED])}


def shared_words(claim, sentences):
    """The simplest way to find the proof. A network that marks sentences worse than this has learned nothing."""
    words = set(key(claim).split())
    return np.array([len(words & set(key(s).split())) for s in sentences], np.float32)


def learn_wikipedia(net, reader, rows, epochs=FEVER_EPOCHS):
    """Keeps the best epoch, measured on Wikipedia pages that are not in the training."""
    unseen, best, history = [r for r in rows if r.held_out], {"f1": -1, "proof first": 0}, []
    simple = float(np.mean([int(shared_words(r.claim, r.sentences).argmax()) in r.proof for r in unseen if r.label != NO_PROOF and len(r.sentences) > 1]))

    def after_epoch(number):
        found = judge(net, reader, [(r.claim, r.title, r.sentences) for r in unseen])
        now = scores([r.label for r in unseen], [int(c.argmax()) for c, _ in found])
        proved = [(r, m) for r, (_, m) in zip(unseen, found) if r.label != NO_PROOF and len(r.sentences) > 1]
        now["proof first"] = float(np.mean([int(m.argmax()) in r.proof for r, m in proved]))
        history.append(now)
        print("   unseen pages:", {k: round(v, 4) for k, v in now.items()}, f"the sentence with the most words of the claim: {simple:.4f}", flush=True)
        if now["f1"] + now["proof first"] > best["f1"] + best["proof first"]:
            best.update(now, state=state(net))
    fit(net, reader, [[r for r in rows if not r.held_out]] * epochs, 3e-4, after_epoch, seed=0)
    restore(net, best["state"])
    return {"rows": len(rows) - len(unseen), "unseen_rows": len(unseen), "epochs": history, "proof first by shared words": simple}


def rows_for(claims, papers, found, seed):
    """The papers that people read for a claim, and some that the search finds but nobody named. Those count as no proof.

    shortcut: nobody read the unnamed papers, a few of them prove the claim too. Labels for all of them would need people.
    """
    rng, out = random.Random(seed), []
    for c in claims:
        wrong = [p for p in found[c.id] if p not in c.cited]
        out += [scifact_row(c, p, papers) for p in [*c.cited, *rng.sample(wrong, min(WRONG_PAPERS, len(wrong)))]]
    return out


def learn_science(net, reader, claims, papers, found, after_epoch):
    fit(net, reader, [rows_for(claims, papers, found, e) for e in range(SCIFACT_EPOCHS)], 1e-4, after_epoch, seed=0)


def cross_validate(net, reader, claims, papers, found):
    """Every claim is judged by a model that did not learn from it. Returns all answers and the chosen settings."""
    start, answers = state(net), [{} for _ in range(SCIFACT_EPOCHS + 1)]
    for fold in range(FOLDS):
        print(f"  part {fold + 1} of {FOLDS}", flush=True)
        restore(net, start)
        unseen = [c for c in claims if c.fold == fold]
        pairs = [(c, p) for c in unseen for p in found[c.id]]

        def after_epoch(number):
            for (c, p), answer in zip(pairs, judge(net, reader, [(c.text, *papers[p]) for c, p in pairs])):
                answers[number + 1].setdefault(c.id, {})[p] = answer
        after_epoch(-1)  # before the first epoch: what Wikipedia alone teaches
        learn_science(net, reader, [c for c in claims if c.fold != fold], papers, found, after_epoch)
    restore(net, start)
    table = [choose(claims, found, a) for a in answers]
    best = best_epoch(table)
    for e, t in enumerate(table):
        print(f"   after {e} epochs:", {k: round(v, 4) for k, v in t.items()}, "<- best" if e == best else "", flush=True)
    said, gold = verdicts(claims, found, answers[best], table[best]["limit"]), [c.verdict for c in claims]
    return answers, {"epochs": best, "by_epoch": table, **table[best], "settings chosen on the other parts": outside(claims, found, answers),
                     "sentence_f1 by shared words": sentence_f1(proven(claims, found, lambda c, p: shared_words(c.text, papers[p][1])), 0),
                     "table": [[Counter(zip(gold, said))[g, s] for s in range(3)] for g in range(3)]}


def best_epoch(table):
    return max(range(1, len(table)), key=lambda e: table[e]["f1"] + table[e]["sentence_f1"])


def outside(claims, found, answers):
    """The settings of each part are chosen on the other four. The best of many settings looks a little too good on the claims that chose it."""
    said = {}
    for fold in range(FOLDS):
        table = [choose([c for c in claims if c.fold != fold], found, a) for a in answers]
        best, part = best_epoch(table), [c for c in claims if c.fold == fold]
        said.update(zip([c.id for c in part], verdicts(part, found, answers[best], table[best]["limit"])))
    return scores([c.verdict for c in claims], [said[c.id] for c in claims])


def verdicts(claims, found, answers, limit):
    return [decide([answers[c.id][p][0] for p in found[c.id]], limit)[0] for c in claims]


def proven(claims, found, marks):
    """[(sentences that prove the claim, marks of all sentences)] for the papers with a proof that the search finds"""
    return [(frozenset().union(*c.proof[p]), marks(c, p)) for c in claims for p in found[c.id] if p in c.proof]


def sentence_f1(pairs, limit):
    chosen = [set(proof_sentences(m, limit)) for _, m in pairs]
    return float(2 * sum(len(g & s) for (g, _), s in zip(pairs, chosen)) / sum(len(g) + len(s) for (g, _), s in zip(pairs, chosen)))


def choose(claims, found, answers):
    """The limits with the best F1. `mark_limit` is chosen on the named papers with a proof: sentence by sentence, again by F1."""
    gold = [c.verdict for c in claims]
    limits = {limit: scores(gold, verdicts(claims, found, answers, limit)) for limit in np.linspace(0.05, 0.95, 37).round(3)}
    limit = max(limits, key=lambda x: limits[x]["f1"])
    pairs = proven(claims, found, lambda c, p: answers[c.id][p][1])
    mark_limit = max(np.linspace(0.05, 0.95, 19).round(3), key=lambda x: sentence_f1(pairs, x))
    return {"limit": float(limit), **limits[limit], "mark_limit": float(mark_limit), "sentence_f1": sentence_f1(pairs, mark_limit)}


def new_net(base, device):
    torch.manual_seed(0)
    net = Net(base)
    add_lora(net.body)
    for head in (net.verdict, net.mark):
        head.requires_grad_(True)
    return net.to(device), Reader(base)


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--compare", action="store_true")
    options.add_argument("--base", default=BASE)
    options = options.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("1. data", flush=True)
    papers, claims, _, audit = load_scifact(FOLDS)
    found = search_results(claims)
    rows, fever_audit = clean_fever(lines(fetch("fever/train.jsonl", FEVER)))
    print("  ", fever_audit, "\n  ", audit, flush=True)
    results = Path("results/checker_training.json")
    report = json.loads(results.read_text()) if results.exists() else {}

    def run(name, base, wikipedia):
        net, reader = new_net(base, device)
        out = {"base": base, "trained_numbers": sum(p.numel() for p in net.parameters() if p.requires_grad)}
        if wikipedia:
            half = data_dir() / f"wikipedia_{hashlib.sha256(repr((base, FEVER_EPOCHS, rows)).encode()).hexdigest()[:12]}.pt"
            if half.exists():  # an interrupted run goes on here. Delete the file after any change of the network or the training
                saved, out["wikipedia"] = torch.load(half)
                restore(net, saved)
            else:
                out["wikipedia"] = learn_wikipedia(net, reader, rows)
                torch.save((state(net), out["wikipedia"]), half)
        answers, out["science"] = cross_validate(net, reader, claims, papers, found)
        # all answers of the folds, so that a later question needs no second training
        Path("results", f"folds_{name}.json".replace(" ", "_")).write_text(json.dumps(
            [{c: {p: [np.round(x.astype(float), 4).tolist() for x in pair] for p, pair in found_papers.items()} for c, found_papers in epoch.items()} for epoch in answers]))
        return net, reader, out

    if options.compare:
        for name, base, wikipedia in (("science only", options.base, False), ("small network", RERANKER, True)):
            print(name, flush=True)
            report[name] = run(name, base, wikipedia)[2]
            results.write_text(json.dumps(report, indent=1))
        return
    start = time.time()
    print("2. learn from Wikipedia, then from science in five parts", flush=True)
    net, reader, out = run("final", options.base, True)
    print(f"3. the final model: all {len(claims)} claims, {out['science']['epochs']} epochs", flush=True)
    learn_science(net, reader, claims, papers, found, lambda number: number + 1 == out["science"]["epochs"])  # stops where the folds were best
    save_lora(net.body, OUT, base=options.base, limit=out["science"]["limit"], mark_limit=out["science"]["mark_limit"],
              **{name: net.get_parameter(name).detach().cpu().numpy() for name in HEADS})
    report["final"] = {**out, "data": {"wikipedia": fever_audit, "science": audit}, "minutes": round((time.time() - start) / 60),
                       "device": torch.cuda.get_device_name() if device == "cuda" else "cpu"}
    results.write_text(json.dumps(report, indent=1))
    print(f"saved {OUT}, {OUT.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
