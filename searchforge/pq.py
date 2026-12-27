"""Product quantization: store a vector in a few bytes and still compare it with a query. Written from scratch.

Each vector is cut into `m` pieces. For every piece we learn 256 typical shapes with k-means and store only the
number (one byte) of the closest one. A 384-dimensional float vector (1536 bytes) becomes `m` bytes.
"""
import numpy as np


def kmeans(x, k, iters, rng):
    centers = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        nearest = np.argmin((centers ** 2).sum(1) - 2 * x @ centers.T, axis=1)
        counts = np.bincount(nearest, minlength=k)
        sums = np.zeros_like(centers)
        np.add.at(sums, nearest, x)
        used = counts > 0
        centers[used] = sums[used] / counts[used, None]
        if not used.all():  # move an unused centre to a random point instead of wasting one of the 256 codes
            centers[~used] = x[rng.choice(len(x), int((~used).sum()), replace=False)]
    return centers


class ProductQuantizer:
    def __init__(self, dim, m=48, seed=0):
        if dim % m:
            raise ValueError(f"dimension {dim} must be divisible by m={m}")
        self.dim, self.m, self.rng = dim, m, np.random.default_rng(seed)

    def _pieces(self, x):
        return np.asarray(x, np.float32).reshape(len(x), self.m, -1)

    def train(self, x, iters=15):
        if len(x) < 256:
            raise ValueError("need at least 256 training vectors")
        p = self._pieces(x)
        self.centers = np.stack([kmeans(p[:, j], 256, iters, self.rng) for j in range(self.m)])
        return self

    def encode(self, x):
        p = self._pieces(x)
        norms = (self.centers ** 2).sum(2)
        return np.stack([np.argmin(norms[j] - 2 * p[:, j] @ self.centers[j].T, axis=1) for j in range(self.m)],
                        axis=1).astype(np.uint8)

    def decode(self, codes):
        return self.centers[np.arange(self.m), codes].reshape(len(codes), self.dim)

    def scores(self, q, codes):
        """Approximate dot products. The query is compared with the 256 shapes once; the rest is table lookups."""
        table = np.einsum("jkd,jd->jk", self.centers, np.asarray(q, np.float32).reshape(self.m, -1))
        return table[np.arange(self.m), codes].sum(1)
