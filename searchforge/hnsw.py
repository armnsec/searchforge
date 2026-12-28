"""HNSW: a graph index for nearest-neighbour search, written from scratch.

Follows Malkov & Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical
Navigable Small World graphs" (2016). Vectors must have length 1, so the dot product is cosine similarity.

Idea: every vector is a node linked to a few near and well-spread neighbours. A few nodes also live on upper
levels, which act like motorways. A search starts at the top, walks greedily towards the query, then explores
level 0 while keeping the `ef` best nodes seen so far. Larger `ef` = better recall, slower search.
"""
import heapq
import math
import random

import numpy as np

from .ranking import top_k


class HNSW:
    def __init__(self, dim, m=16, ef_construction=100, seed=0):
        self.m, self.ef_construction = m, ef_construction
        self.vectors = np.zeros((1024, dim), np.float32)
        self.links = []        # links[slot][level] = neighbour slots
        self.deleted = set()   # deleted nodes stay in the graph as stepping stones but are never returned
        self.entry = None
        self.rng = random.Random(seed)
        self.comparisons = 0   # similarity computations: a cost measure that does not depend on the machine

    def __len__(self):
        return len(self.links)

    def add(self, vector):
        slot = len(self.links)
        if slot == len(self.vectors):
            self.vectors = np.concatenate([self.vectors, np.zeros_like(self.vectors)])
        self.vectors[slot] = vector
        level = int(-math.log(1.0 - self.rng.random()) / math.log(self.m))
        self.links.append([[] for _ in range(level + 1)])
        if self.entry is None:
            self.entry = slot
            return slot
        q, start, top = self.vectors[slot], [self.entry], len(self.links[self.entry]) - 1
        for lv in range(top, level, -1):
            start = [self._explore(q, start, 1, lv)[0][1]]
        for lv in range(min(top, level), -1, -1):
            found = self._explore(q, start, self.ef_construction, lv)
            chosen = self._spread(found, self.m)
            self.links[slot][lv] = chosen
            limit = 2 * self.m if lv == 0 else self.m
            for n in chosen:
                back = self.links[n][lv]
                back.append(slot)
                if len(back) > limit:
                    sims = (self.vectors[back] @ self.vectors[n]).tolist()
                    self.links[n][lv] = self._spread(sorted(zip(sims, back), reverse=True), limit)
            start = [n for _, n in found]
        if level > top:
            self.entry = slot
        return slot

    def _spread(self, found, limit):
        """Prefer neighbours that are closer to the node than to each other, so links lead in different directions."""
        if len(found) <= limit:
            return [n for _, n in found]
        ids = [n for _, n in found]
        between = self.vectors[ids] @ self.vectors[ids].T
        nearest_chosen = np.full(len(ids), -np.inf, np.float32)
        chosen, skipped = [], []
        for i, (sim, _) in enumerate(found):
            if nearest_chosen[i] < sim:
                chosen.append(i)
                if len(chosen) == limit:
                    break
                np.maximum(nearest_chosen, between[i], out=nearest_chosen)
            else:
                skipped.append(i)
        return [ids[i] for i in (chosen + skipped)[:limit]]

    def _explore(self, q, start, ef, level, keep=None):
        """Best-first walk on one level. Returns up to ef pairs (similarity, slot), best first."""
        seen = set(start)
        sims = (self.vectors[start] @ q).tolist()
        self.comparisons += len(start)
        frontier = [(-s, n) for s, n in zip(sims, start)]
        best = [(s, n) for s, n in zip(sims, start) if keep is None or keep(n)]
        heapq.heapify(frontier)
        heapq.heapify(best)
        while len(best) > ef:
            heapq.heappop(best)
        while frontier:
            neg, node = heapq.heappop(frontier)
            if len(best) >= ef and -neg < best[0][0]:
                break  # every node left is worse than the worst result we keep
            fresh = [n for n in self.links[node][level] if n not in seen]
            if not fresh:
                continue
            seen.update(fresh)
            self.comparisons += len(fresh)
            for s, n in zip((self.vectors[fresh] @ q).tolist(), fresh):
                if len(best) < ef or s > best[0][0]:
                    heapq.heappush(frontier, (-s, n))
                    if keep is None or keep(n):
                        heapq.heappush(best, (s, n))
                        if len(best) > ef:
                            heapq.heappop(best)
        return sorted(best, reverse=True)

    def search(self, q, k, ef=64, allowed=None):
        """Up to k pairs (similarity, slot), best first. `allowed` limits the results to a set of slots."""
        if self.entry is None:
            return []
        start = [self.entry]
        for lv in range(len(self.links[self.entry]) - 1, 0, -1):
            start = [self._explore(q, start, 1, lv)[0][1]]
        keep = None
        if self.deleted or allowed is not None:
            def keep(n):
                return n not in self.deleted and (allowed is None or n in allowed)
        return self._explore(q, start, max(ef, k), 0, keep)[:k]

    def exact(self, q, k, slots):
        """Brute-force search over the given slots: the ground truth, and the better plan for tiny subsets."""
        slots = np.sort(np.fromiter(slots, int, len(slots)))
        self.comparisons += len(slots)
        sims = self.vectors[slots] @ q
        return [(float(sims[i]), int(slots[i])) for i in top_k(sims, k)]

    def save(self, file, **extra):
        flat = [n for node in self.links for level in node for n in level]
        np.savez(file, vectors=self.vectors[:len(self)], levels=[len(n) for n in self.links],
                 sizes=[len(level) for node in self.links for level in node], flat=np.array(flat, np.int32),
                 entry=-1 if self.entry is None else self.entry, m=self.m, ef=self.ef_construction, **extra)

    @classmethod
    def load(cls, data):
        index = cls(data["vectors"].shape[1], int(data["m"]), int(data["ef"]), seed=len(data["levels"]))
        index.vectors = data["vectors"].copy()
        flat, sizes, at = data["flat"].tolist(), iter(data["sizes"].tolist()), 0
        for levels in data["levels"].tolist():
            node = []
            for _ in range(levels):
                size = next(sizes)
                node.append(flat[at:at + size])
                at += size
            index.links.append(node)
        index.entry = None if int(data["entry"]) < 0 else int(data["entry"])
        return index
