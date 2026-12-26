from __future__ import annotations

import hashlib
import re
from collections import defaultdict

import numpy as np

MERSENNE_PRIME = (1 << 61) - 1
WORD_RE = re.compile(r"[a-z0-9]+")


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _shingle_hashes(text: str, k: int = 3) -> np.ndarray:
    tokens = WORD_RE.findall(text.lower())
    if not tokens:
        return np.array([0], dtype=np.uint64)
    if len(tokens) < k:
        shingles = [" ".join(tokens)]
    else:
        shingles = [" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)]
    # 64-bit stable blake2b hashes per unique k-shingle
    vals = [
        int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little") % MERSENNE_PRIME
        for s in set(shingles)
    ]
    return np.asarray(vals, dtype=np.uint64)


class MinHashLSHDeduplicator:
    """O(N) MinHash + Locality-Sensitive Hashing (LSH) banding near-duplicate detector.

    Scales linearly in memory & time (no O(N^2) pairwise similarity matrix).
    With num_perm=128, bands=16 (rows=8), S-curve inflection threshold is ~(1/16)^(1/8) = 0.707.
    Candidate pairs are verified by exact MinHash Jaccard >= jaccard_threshold.
    """

    def __init__(
        self,
        num_perm: int = 128,
        num_bands: int = 16,
        jaccard_threshold: float = 0.80,
        shingle_k: int = 3,
        seed: int = 42,
    ) -> None:
        if num_perm % num_bands != 0:
            raise ValueError("num_perm must be divisible by num_bands")
        self.num_perm = num_perm
        self.num_bands = num_bands
        self.rows_per_band = num_perm // num_bands
        self.jaccard_threshold = jaccard_threshold
        self.shingle_k = shingle_k

        rng = np.random.default_rng(seed)
        # Keep coefficients < 2^31 so (a * x + b) stays safely within uint64 without overflow
        self._a = rng.integers(1, (1 << 31) - 1, size=(1, num_perm), dtype=np.uint64)
        self._b = rng.integers(0, (1 << 31) - 1, size=(1, num_perm), dtype=np.uint64)

    def _signature(self, text: str) -> np.ndarray:
        sh = _shingle_hashes(text, k=self.shingle_k)
        # Reduce shingle hashes to 31-bit space before vectorized universal hashing
        x = (sh & np.uint64(0x7FFFFFFF))[:, None]
        hashes = (x * self._a + self._b) % np.uint64(0x7FFFFFFF)
        return hashes.min(axis=0).astype(np.uint32)

    def deduplicate(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
        """Returns (keep_mask, cluster_ids, num_duplicates_dropped)."""
        n = len(texts)
        if n <= 1:
            return np.ones(n, dtype=bool), np.arange(n, dtype=np.int32), 0

        sigs = np.vstack([self._signature(t) for t in texts])
        uf = _UnionFind(n)
        buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(self.num_bands)]

        r = self.rows_per_band
        for idx in range(n):
            sig = sigs[idx]
            candidates: set[int] = set()
            for b in range(self.num_bands):
                key = sig[b * r : (b + 1) * r].tobytes()
                bucket = buckets[b][key]
                if bucket:
                    candidates.update(bucket[:16])  # Cap bucket fanout for O(N) worst-case guarantee
                bucket.append(idx)

            for cand in candidates:
                est_jaccard = float(np.mean(sig == sigs[cand]))
                if est_jaccard >= self.jaccard_threshold:
                    uf.union(cand, idx)

        roots = np.asarray([uf.find(i) for i in range(n)], dtype=np.int32)
        seen: set[int] = set()
        keep_mask = np.zeros(n, dtype=bool)
        for i, root in enumerate(roots):
            if int(root) not in seen:
                seen.add(int(root))
                keep_mask[i] = True

        dropped = int(n - keep_mask.sum())
        return keep_mask, roots, dropped
