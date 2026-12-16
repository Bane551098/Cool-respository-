"""Count-based n-gram memory: no gradients, no training cost, learns online as it reads."""
import numpy as np


class Memory:
    """Interpolated Witten-Bell n-gram over ids 0..V-1, orders 0..N."""

    def __init__(self, V, N):
        self.V, self.N = V, N
        self.t = [dict() for _ in range(N + 1)]

    def add(self, hist, w):
        for k in range(self.N + 1):
            if k > len(hist):
                break
            c = tuple(hist[len(hist) - k:])
            d = self.t[k].get(c)
            if d is None:
                d = self.t[k][c] = {}
            d[w] = d.get(w, 0) + 1

    def dist(self, hist):
        p = np.full(self.V, 1.0 / self.V)
        for k in range(self.N + 1):
            if k > len(hist):
                break
            d = self.t[k].get(tuple(hist[len(hist) - k:]))
            if not d:
                break  # longer contexts are unseen too
            tot, types = sum(d.values()), len(d)
            a = np.zeros(self.V)
            a[list(d.keys())] = list(d.values())
            p = (a + types * p) / (tot + types)
        return p

    def dist_loo(self, hist, w):
        """Distribution at a training position with that position's own occurrence removed
        (leave-one-out), so a model trained on top of it cannot peek at the answer."""
        p = np.full(self.V, 1.0 / self.V)
        for k in range(self.N + 1):
            if k > len(hist):
                break
            d = self.t[k].get(tuple(hist[len(hist) - k:]))
            if not d:
                break
            a = np.zeros(self.V)
            a[list(d.keys())] = list(d.values())
            a[w] -= 1
            tot, types = a.sum(), (a > 0).sum()
            if tot == 0:
                break  # context only ever seen here
            p = (a + types * p) / (tot + types)
        return p
