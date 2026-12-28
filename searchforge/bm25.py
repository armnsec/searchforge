"""BM25 keyword search on an inverted index that supports adding and removing documents."""
import math
import re
from collections import Counter

import numpy as np

from .ranking import top_k

STOP = frozenset("a an and are as at be by for from has have in is it its of on or that the this to was were which with".split())


def stem(w):
    """Light plural stemmer (Harman's s-stemmer). It only touches plurals, so 'virus' and 'mass' stay intact."""
    if len(w) > 4 and w.endswith("ies") and not w.endswith(("eies", "aies")):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("es") and not w.endswith(("aes", "ees", "oes")):
        return w[:-1]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("us", "ss")):
        return w[:-1]
    return w


def tokenize(text):
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class BM25:
    def __init__(self, k1=0.9, b=0.4):
        self.k1, self.b = k1, b
        self.postings = {}          # term -> {slot: how often the term occurs there}
        self.terms = {}             # slot -> its terms, needed to remove the document again
        self.lengths = np.zeros(1024)
        self.total_length = 0
        self._arrays = {}           # term -> postings as numpy arrays, dropped when the term changes

    def add(self, slot, text):
        counts = Counter(tokenize(text))
        while slot >= len(self.lengths):
            self.lengths = np.concatenate([self.lengths, np.zeros_like(self.lengths)])
        self.lengths[slot] = sum(counts.values())
        self.total_length += self.lengths[slot]
        self.terms[slot] = tuple(counts)
        for term, n in counts.items():
            self.postings.setdefault(term, {})[slot] = n
            self._arrays.pop(term, None)

    def remove(self, slot):
        for term in self.terms.pop(slot):
            del self.postings[term][slot]
            if not self.postings[term]:
                del self.postings[term]
            self._arrays.pop(term, None)
        self.total_length -= self.lengths[slot]
        self.lengths[slot] = 0

    def search(self, query, k, allowed=None):
        """Best k documents as [(score, slot)], best first. Documents that share no term are left out."""
        n_docs = len(self.terms)
        if not n_docs:
            return []
        average = max(self.total_length / n_docs, 1e-9)
        scores = np.zeros(len(self.lengths))
        for term, count in Counter(tokenize(query)).items():
            if term not in self.postings:
                continue
            if term not in self._arrays:
                post = self.postings[term]
                self._arrays[term] = np.fromiter(post, int, len(post)), np.fromiter(post.values(), float, len(post))
            slots, tf = self._arrays[term]
            idf = math.log(1 + (n_docs - len(slots) + 0.5) / (len(slots) + 0.5))
            norm = self.k1 * (1 - self.b + self.b * self.lengths[slots] / average)
            scores[slots] += count * idf * tf * (self.k1 + 1) / (tf + norm)
        hits = np.flatnonzero(scores)
        if allowed is not None:
            hits = np.array([h for h in hits.tolist() if h in allowed], int)
        order = hits[top_k(scores[hits], k)]
        return [(float(scores[s]), int(s)) for s in order]
