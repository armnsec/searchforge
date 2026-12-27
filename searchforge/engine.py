"""The database: durable storage + keyword index + vector index + fusion + reranking."""
import operator
import threading
import uuid
import zipfile
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .hnsw import HNSW
from .log import Log, pack
from .ranking import top_k, weighted_rrf

OPS = {"eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "lte": operator.le, "gt": operator.gt,
       "gte": operator.ge, "in": lambda a, b: a in b}


def matches(meta, where):
    """where = {"lang": "en", "year": {"gte": 2015, "lt": 2020}}. A missing field never matches."""
    for field, cond in where.items():
        if field not in meta:
            return False
        for op, value in (cond if isinstance(cond, dict) else {"eq": cond}).items():
            if op not in OPS:
                raise ValueError(f"unknown filter operator '{op}', use one of {sorted(OPS)}")
            try:
                if not OPS[op](meta[field], value):
                    return False
            except TypeError:  # e.g. text compared with a number
                return False
    return True


def scan_is_faster(allowed, total):
    """Planner: with a strict filter the graph walk visits many nodes it may not return. Limits measured in bench_index.py."""
    return allowed < max(1000, 0.2 * total)


class SearchEngine:
    """embed(texts) -> unit vectors. rerank(query, texts) -> scores. Both are plain functions, easy to swap."""

    def __init__(self, path, embed, rerank=None, lexical_weight=0.5, k1=0.9, b=0.4):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.embed, self.rerank, self.lexical_weight = embed, rerank, lexical_weight
        self.bm25_params = (k1, b)
        self.lock = threading.RLock()
        self.log = Log(self.path / "data.log")
        self._reset()
        if self.log.records:
            self.generation = self.log.records[0][0]["generation"]
            self._load_graph()
            for record, vector in self.log.records[1:]:
                self._apply(record, vector)
        else:
            self.generation = uuid.uuid4().hex
            self.log.append(pack({"generation": self.generation}))
        self.log.records = None

    def _reset(self):
        self.docs, self.slot_of = [], {}  # docs[slot] = (id, text, meta) or None when deleted
        self.bm25, self.graph = BM25(*self.bm25_params), None

    def _load_graph(self):
        """Reuse the saved graph only if it was built from this very log; otherwise it is rebuilt from the log."""
        try:
            with np.load(self.path / "graph.npz") as data:
                if str(data["generation"]) == self.generation:
                    self.graph = HNSW.load(data)
        except (FileNotFoundError, zipfile.BadZipFile, KeyError, ValueError, EOFError):
            self.graph = None

    def _apply(self, record, vector):
        """The only place that changes state. Live writes and crash recovery both come through here."""
        old = self.slot_of.pop(record["id"], None)
        if old is not None:
            self.docs[old] = None
            self.bm25.remove(old)
            self.graph.deleted.add(old)
        if record["op"] == "put":
            slot = len(self.docs)
            self.docs.append((record["id"], record["text"], record["meta"]))
            self.slot_of[record["id"]] = slot
            self.bm25.add(slot, record["text"])
            if self.graph is None:
                self.graph = HNSW(len(vector))
            if slot >= len(self.graph):  # already there when the graph came from a checkpoint
                self.graph.add(vector)

    def upsert(self, docs):
        """docs = [{"id", "text", "meta"?}]. Returns once every document is safely on disk."""
        if not docs:
            return
        vectors = np.asarray(self.embed([d["text"] for d in docs]), np.float32)
        with self.lock:
            size = vectors.shape[1] if self.graph is None else self.graph.vectors.shape[1]
            if vectors.shape != (len(docs), size):  # check before the log: a stored record must always be readable
                raise ValueError(f"expected {len(docs)} vectors of length {size}, got {vectors.shape}. Was the database filled with another model?")
            for d, v in zip(docs, vectors):
                record = {"op": "put", "id": d["id"], "text": d["text"], "meta": d.get("meta") or {}}
                self.log.append(pack(record, v))
                self._apply(record, v)

    def delete(self, doc_id):
        with self.lock:
            if doc_id not in self.slot_of:
                return False
            record = {"op": "del", "id": doc_id}
            self.log.append(pack(record))
            self._apply(record, None)
            return True

    def _nearest(self, q, k, allowed):
        if allowed is not None and scan_is_faster(len(allowed), len(self.slot_of)):
            return self.graph.exact(q, k, allowed)
        return self.graph.search(q, k, ef=max(2 * k, 64), allowed=allowed)

    def search(self, query, k=10, where=None, mode="hybrid", depth=100, rerank_top=30):
        """rerank_top: how many hits the slow model reads, 0 leaves it out."""
        if mode not in ("hybrid", "keyword", "vector"):
            raise ValueError("mode must be hybrid, keyword or vector")
        reread = self.rerank and rerank_top > 0
        q = self.embed([query])[0] if mode != "keyword" else None
        with self.lock:
            if not self.slot_of:
                return []
            allowed = None
            if where:
                # shortcut: checks every document's metadata, add per-field indexes beyond ~100k documents
                allowed = {s for s in self.slot_of.values() if matches(self.docs[s][2], where)}
            lexical = [s for _, s in self.bm25.search(query, depth, allowed)] if mode != "vector" else []
            nearest = [s for _, s in self._nearest(q, depth, allowed)] if mode != "keyword" else []
            w = self.lexical_weight
            order = weighted_rrf((lexical, nearest), (w, 1 - w))
            hits = [(s, *self.docs[s]) for s in order[:max(k, rerank_top) if reread else k]]
        scores = None
        if reread and hits:  # the slow model runs outside the lock, so writers are not blocked
            scores = self.rerank(query, [h[2] for h in hits])
            best = top_k(scores, len(hits))
            hits, scores = [hits[i] for i in best], [float(scores[i]) for i in best]
        rank = [{s: i for i, s in enumerate(r, 1)} for r in (lexical, nearest)]
        return [{"id": i, "text": t, "meta": m, "keyword_rank": rank[0].get(s), "vector_rank": rank[1].get(s),
                 "rerank_score": scores[n] if scores else None} for n, (s, i, t, m) in enumerate(hits[:k])]

    def checkpoint(self):
        """Save the graph so the next start does not have to rebuild it."""
        with self.lock:
            if self.graph is None:
                return
            tmp = self.path / "graph.tmp"
            with open(tmp, "wb") as f:
                self.graph.save(f, generation=self.generation)
            tmp.replace(self.path / "graph.npz")

    def compact(self):
        """Drop deleted and overwritten documents from disk and memory."""
        with self.lock:
            live = [(self.docs[s], self.graph.vectors[s].copy()) for s in sorted(self.slot_of.values())]
            generation = uuid.uuid4().hex  # an old graph.npz no longer matches, even if we crash right here
            records = [({"op": "put", "id": i, "text": t, "meta": m}, v) for (i, t, m), v in live]
            self.log.replace([pack({"generation": generation})] + [pack(r, v) for r, v in records])
            self.generation = generation
            self._reset()
            for record, vector in records:
                self._apply(record, vector)
            self.checkpoint()

    def stats(self):
        with self.lock:
            return {"documents": len(self.slot_of), "deleted_not_compacted": len(self.docs) - len(self.slot_of),
                    "terms": len(self.bm25.postings), "log_bytes": (self.path / "data.log").stat().st_size}

    def close(self):
        self.log.close()
