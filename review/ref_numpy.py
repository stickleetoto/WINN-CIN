"""Independent float64 reference of signed CIN-T-R1-iso, written from Research Spec v0.3 sec. 2.2-2.4.

Deliberately explicit (per-cell / per-face Python loops, no np.roll) so that it shares no code path or
indexing trick with src/face.py (torch, roll-based) or reference/phase2/cin_p2.py (JAX, roll-based).

Conventions (spec 2.1):
  face e=(p,a) is shared by cube p and p+e_a; signed state s[a][p].
  cube view: w[p,+a] = s[a][p],  w[p,-a] = -s[a][p-e_a]   (positive = leaving p)
  rectified view: o = relu(w) (outflow), r = relu(-w) (inflow)
  R1-iso drive  G[p,i] = sum_{c: face(c) != i} alpha[cls(i,c)] * v[p,c]
      cls = (opposite face -> 0 / adjacent face -> 1) + 2*(c is an inflow channel)
  fold(G)_e = 0.5 * (G[p,+a] - G[q,-a]),  q = p+e_a
  d_e = kap . (f_p - f_q),  f = (h, x_1..x_K)
  s'_e = m_e * ((1-rho) s_e + rho * tanh(d_e + fold_e))
  transport with the *previous* gates: g = relu(w), pi = g / max(1, sum g), h' = h - sum pi h + inflow
Face index i = 2a (+a) or 2a+1 (-a); opposite(i) = i ^ 1.
"""
import itertools
import numpy as np


def relu(x):
    return x if x > 0 else 0.0


class RefCIN:
    def __init__(self, shape, aiso, kap, rho=0.5):
        self.shape = tuple(shape)
        self.D = len(shape)
        self.aiso = np.asarray(aiso, np.float64)
        self.kap = np.asarray(kap, np.float64)
        self.rho = rho
        self.cells = list(itertools.product(*[range(n) for n in self.shape]))

    def nb(self, p, a, d):
        q = list(p)
        q[a] += d
        if 0 <= q[a] < self.shape[a]:
            return tuple(q)
        return None

    def face_mask(self, free):
        m = np.zeros((self.D,) + self.shape)
        for p in self.cells:
            for a in range(self.D):
                q = self.nb(p, a, +1)
                if q is not None and free[p] > 0 and free[q] > 0:
                    m[(a,) + p] = 1.0
        return m

    def view(self, s, p):
        """w[p, i] for the 2D faces of cube p (zero across the lattice boundary)."""
        w = np.zeros(2 * self.D)
        for a in range(self.D):
            w[2 * a] = s[(a,) + p]
            q = self.nb(p, a, -1)
            w[2 * a + 1] = -s[(a,) + q] if q is not None else 0.0
        return w

    def drive(self, s, p):
        w = self.view(s, p)
        n = 2 * self.D
        v = np.array([relu(x) for x in w] + [relu(-x) for x in w])  # 2n channels
        G = np.zeros(n)
        for i in range(n):
            tot = 0.0
            for c in range(2 * n):
                face_c = c % n
                if face_c == i:
                    continue
                cls = (0 if face_c == (i ^ 1) else 1) + 2 * (c // n)
                tot += self.aiso[cls] * v[c]
            G[i] = tot
        return G

    def step(self, s, h, x, mask):
        """s: (D,*shape) gates, h: shape content, x: (K,*shape) static fields, mask: (D,*shape)."""
        s_new = np.zeros_like(s)
        h_new = h.copy()
        # gate update (uses current content h, current gates s)
        for p in self.cells:
            Gp = self.drive(s, p)
            for a in range(self.D):
                q = self.nb(p, a, +1)
                if q is None or mask[(a,) + p] == 0:
                    continue
                Gq = self.drive(s, q)
                fold = 0.5 * (Gp[2 * a] - Gq[2 * a + 1])
                fp = np.concatenate(([h[p]], x[(slice(None),) + p]))
                fq = np.concatenate(([h[q]], x[(slice(None),) + q]))
                d = float(self.kap @ (fp - fq))
                s_new[(a,) + p] = (1 - self.rho) * s[(a,) + p] + self.rho * np.tanh(d + fold)
        # transport (uses previous gates s)
        for p in self.cells:
            w = self.view(s, p)
            g = np.array([relu(x_) for x_ in w])
            denom = max(1.0, g.sum())
            for i in range(2 * self.D):
                if g[i] == 0:
                    continue
                a, sign = i // 2, (+1 if i % 2 == 0 else -1)
                q = self.nb(p, a, sign)
                assert q is not None, "positive outflow across the lattice boundary"
                amount = g[i] / denom * h[p]
                h_new[p] -= amount
                h_new[q] += amount
        return s_new, h_new
