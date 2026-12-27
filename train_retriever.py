"""Fine-tune the embedding model on scientific text with LoRA and a contrastive loss.

Stage 1 needs no labels: a paper's title should land close to its own abstract.
Stage 2 uses the labelled `fit` claims plus hard negatives: papers that look right to BM25 or the base model but are not.
The best checkpoint is picked on `dev` claims. `test` claims are never read here.

    python train_retriever.py      # about 40 minutes on a 6-core laptop CPU, writes adapters/retriever.npz
"""
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from searchforge.bm25 import BM25
from searchforge.data import load
from searchforge.neural import Encoder, add_lora, save_lora
from searchforge.ranking import ndcg, top_k

SEED, BATCH, TEMPERATURE = 0, 16, 0.05
TITLE_PAIRS, TRAIN_TOKENS = 2592, 160  # kept small so the whole run fits on a laptop CPU


def info_nce(q, d, same):
    """Each query must pick its own document out of all documents in the batch.

    q: (n, dim), d: (m, dim) with d[i] the right answer for q[i]. same[i, j] marks other correct answers, which are
    removed so the model is not punished for finding them.
    """
    logits = (q @ d.T / TEMPERATURE).masked_fill(same, -torch.inf)
    return F.cross_entropy(logits, torch.arange(len(q)))


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    data = load()
    texts, enc = data.texts, Encoder()
    base = enc.encode_cached(texts)
    enc.max_length = TRAIN_TOKENS
    bm25 = BM25()
    for i, t in enumerate(texts):
        bm25.add(i, t)

    fit, dev = list(data.rels["fit"]), list(data.rels["dev"])
    vectors = dict(zip(fit + dev, enc.encode([data.queries[q] for q in fit + dev])))

    def lookalikes(q, k):
        found = [s for _, s in bm25.search(data.queries[q], k)] + top_k(base @ vectors[q], k).tolist()
        return [s for s in dict.fromkeys(found)]

    hard = {q: [s for s in lookalikes(q, 20) if s not in data.rels["fit"][q]] for q in fit}
    # dev is scored on a smaller pool (every right answer + lookalikes): enough to compare checkpoints, 5x faster
    pool = sorted({s for q in dev for s in lookalikes(q, 5)} | {s for q in dev for s in data.rels["dev"][q]})

    def dev_score():
        enc.model.eval()
        docs, qs = enc.encode([texts[i] for i in pool]), enc.encode([data.queries[q] for q in dev])
        return float(np.mean([ndcg([pool[i] for i in top_k(docs @ v, 10)], data.rels["dev"][q]) for q, v in zip(dev, qs)]))

    history = [{"stage": "base model", "dev_pool_ndcg@10": dev_score()}]
    print(f"pool {len(pool)} docs", history[-1], flush=True)
    params = add_lora(enc.model)
    total = sum(p.numel() for p in enc.model.parameters())
    trainable = sum(p.numel() for p in params)
    best = history[0]["dev_pool_ndcg@10"]

    def title_batches():
        order = random.sample(range(len(texts)), TITLE_PAIRS)
        for i in range(0, len(order) - BATCH + 1, BATCH):
            rows = order[i:i + BATCH]
            yield ([data.titles[r] for r in rows], [data.abstracts[r] for r in rows], torch.zeros(BATCH, BATCH, dtype=bool))

    def claim_batches():
        order = random.sample(fit, len(fit))
        for i in range(0, len(order) - BATCH + 1, BATCH):
            rows = order[i:i + BATCH]
            right = [random.choice(list(data.rels["fit"][q])) for q in rows]
            docs = right + [random.choice(hard[q]) for q in rows]
            same = torch.tensor([[j != i and d in data.rels["fit"][q] for j, d in enumerate(docs)] for i, q in enumerate(rows)])
            yield [data.queries[q] for q in rows], [texts[d] for d in docs], same

    for stage, batches, epochs, lr, steps in (("titles", title_batches, 1, 2e-4, TITLE_PAIRS // BATCH),
                                              ("claims", claim_batches, 5, 2e-4, len(fit) // BATCH)):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        n, warm = epochs * steps, max(1, epochs * steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, s / n)))))
        for epoch in range(1, epochs + 1):
            enc.model.train()
            t, losses = time.time(), []
            for qs, ds, same in batches():
                loss = info_nce(enc.forward(qs), enc.forward(ds), same)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                losses.append(loss.item())
            score = dev_score()
            history.append({"stage": stage, "epoch": epoch, "loss": float(np.mean(losses)), "dev_pool_ndcg@10": score,
                            "seconds": round(time.time() - t)})
            print(history[-1], flush=True)
            if score > best:
                best = score
                Path("adapters").mkdir(exist_ok=True)
                save_lora(enc.model, "adapters/retriever.npz")
                history[-1]["saved"] = True
    Path("results").mkdir(exist_ok=True)
    Path("results/training.json").write_text(json.dumps(
        {"seed": SEED, "fit_queries": len(fit), "dev_queries": len(dev), "dev_pool_docs": len(pool),
         "trainable_parameters": trainable, "total_parameters": total, "history": history}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
