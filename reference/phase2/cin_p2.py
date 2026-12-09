"""cin_p2.py -- WINN/CIN Phase 2: unified models, tasks, baselines, hand-built solutions (JAX, CPU).

Model kinds (all share one interface: static cell fields X, content injections, cell mask, readout masks):
  T          persistent face gates + conserved cell content (CIN-T). Interference rule on the gates:
             none | F1 | F2 | F3 (raw signed view, as in Phase 1) | R1 | R2 (rectified view: outflow o=relu(w),
             inflow r=relu(-w); R1 = linear, R2 = linear + products of the 15 face pairs)
  Tstatic    gates are a fixed function of the static inputs (no gate dynamics)
  Tstateless gates recomputed every step from cell features; cells get M hidden channels (7-point local rule)
  NCA        generic cell-state NCA (3^3 perception, MLP, residual update)
  cNCA       mass-conserving NCA (softmax redistribution of a mass channel by learned affinity)
  F          face-state-only CIN (CIN-F), no content
Usage: python cin_p2.py handbuilt | suiteG | suiteP | hier
"""
import itertools, json, math, os, sys, time
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from scipy import ndimage
import cin_lab as L1

tmap = jax.tree_util.tree_map
relu = jax.nn.relu


def face_masks(cm, edge):
    D = edge.shape[0]
    return jnp.stack([edge[a] * cm * jnp.roll(cm, -1, axis=a) for a in range(D)])


class P2Model:
    def __init__(self, shape, kind='T', gates='signed', rule='F1', iso=False, program=False, K=1,
                 M=3, hidden=8, rho=0.5, emb=3):
        self.shape, self.D = tuple(shape), len(shape)
        D = self.D
        self.nF = 2 * D
        self.kind, self.gates, self.rule, self.iso, self.program = kind, gates, rule, iso, program
        self.K, self.M, self.hidden, self.rho = K, M, hidden, rho
        self.emb = emb if program else 0
        self.signed = gates == 'signed'
        self.nstate = D if self.signed else 2 * D
        self.edge = jnp.asarray(L1.face_mask(shape, False))
        self.faces = kind in ('T', 'Tstatic', 'Tstateless', 'F')
        if kind in ('Tstatic', 'Tstateless'):
            self.rule = 'none'
        if kind == 'F' and rule == 'F1':
            self.rule = 'F2'
        self.Fdim = {'T': 1 + K, 'Tstatic': K, 'Tstateless': 1 + K + M, 'F': 1 + K}.get(kind, 0)
        self.view = 'rect' if self.rule.startswith('R') else 'lin'
        self.has_beta = self.rule in ('F2', 'F3', 'R2')
        self.has_a = self.rule == 'F3'
        nF = self.nF
        if self.signed:
            out_face = np.arange(nF)
            in_face = np.arange(nF) if self.view == 'lin' else np.concatenate([np.arange(nF)] * 2)
        else:
            out_face = np.concatenate([np.arange(nF)] * 2)
            in_face = out_face.copy()
        self.Cout, self.Cin = len(out_face), len(in_face)
        A = out_face[:, None] != in_face[None, :]
        j = np.arange(self.Cin)
        B = ((j[None, :, None] < j[None, None, :]) & (in_face[None, :, None] != in_face[None, None, :])
             & (out_face[:, None, None] != in_face[None, :, None]) & (out_face[:, None, None] != in_face[None, None, :]))
        self.A, self.B = jnp.asarray(A, jnp.float32), jnp.asarray(B, jnp.float32)
        self.nA, self.nB, self.npairs = int(A.sum()), int(B.sum()), int((B.sum(0) > 0).sum())
        rel = (in_face[None, :] != (out_face[:, None] ^ 1)).astype(int)       # 0 opposite face, 1 adjacent face
        typ = (np.arange(self.Cin)[None, :] // nF) * np.ones((self.Cout, 1), int)
        self.cls = jnp.asarray(rel + 2 * typ)
        self.n_iso = 2 * (self.Cin // nF)

    # ------------------------------------------------------------------ parameters
    def init(self, key, scale=0.2):
        k = jax.random.split(key, 12)
        nrm = jax.random.normal
        D, K, M = self.D, self.K, self.M
        p = {}
        if self.faces:
            if self.signed:
                kap = 0.1 * nrm(k[0], (self.Fdim,))
                if self.kind in ('T', 'Tstateless'):
                    kap = kap.at[0].add(0.3)
                p['kap'] = kap
            else:
                p['ka'] = 0.1 * nrm(k[0], (self.Fdim,))
                p['kb'] = 0.1 * nrm(k[1], (self.Fdim,))
                p['b'] = jnp.array(0.2)
            if self.rule != 'none':
                if self.iso:
                    p['aiso'] = scale * nrm(k[2], (self.n_iso,))
                else:
                    p['alpha'] = scale * nrm(k[2], (self.Cout, self.Cin))
                if self.has_beta:
                    p['beta'] = scale * nrm(k[3], (self.Cout, self.Cin, self.Cin))
                if self.has_a:
                    p['a'] = scale * nrm(k[4], (self.Cout, self.Cin))
            if self.program:
                p['theta'] = 0.1 * nrm(k[5], (self.nstate,) + self.shape)
                p['gam'] = 0.1 * nrm(k[6], (K, self.nstate) + self.shape)
            if self.kind == 'Tstateless':
                p['wz'] = 0.3 * nrm(k[7], (M, self.Fdim, 7))
                p['bz'] = jnp.zeros(M)
            if self.kind == 'F':
                p['cout'] = jnp.array(1.0)
        else:
            cin = M + K + 1 + self.emb + (1 if self.kind == 'cNCA' else 0)
            cout = M + (1 if self.kind == 'cNCA' else 0)
            p['w1'] = nrm(k[8], (self.hidden, cin) + (3,) * D) / math.sqrt(cin * 3 ** D)
            p['b1'] = jnp.zeros(self.hidden)
            p['w2'] = jnp.zeros((cout, self.hidden))
            p['b2'] = jnp.zeros(cout)
            if self.emb:
                p['emb'] = 0.1 * nrm(k[9], (self.emb,) + self.shape)
        return p

    def n_params(self, p):
        return int(sum(np.prod(v.shape) for v in jax.tree_util.tree_leaves(p)))

    def n_rule_params(self, p):
        return int(sum(np.prod(v.shape) for kk, v in p.items() if kk not in ('theta', 'gam', 'emb')))

    def state_floats_per_cell(self):
        return {'T': self.nstate + 1, 'Tstatic': 1, 'Tstateless': 1 + self.M, 'NCA': self.M,
                'cNCA': 1 + self.M, 'F': self.nstate}[self.kind]

    def macs_per_cell(self):
        f = 0
        if self.faces:
            f += self.nstate * self.Fdim * (1 if self.signed else 2)
            if self.rule != 'none':
                f += self.nA
            if self.has_beta:
                f += self.npairs + self.nB
            if self.has_a:
                f += self.nA + self.Cout
            if self.program:
                f += self.K * self.nstate
            if self.kind != 'F':
                f += 4 * self.nF
            if self.kind == 'Tstateless':
                f += 7 * self.Fdim * self.M
        else:
            cin = self.M + self.K + 1 + self.emb + (1 if self.kind == 'cNCA' else 0)
            cout = self.M + (1 if self.kind == 'cNCA' else 0)
            f += 27 * cin * self.hidden + self.hidden * cout + (14 if self.kind == 'cNCA' else 0)
        return f

    # ------------------------------------------------------------------ pieces
    def alpha(self, p):
        return (p['aiso'][self.cls] if self.iso else p['alpha']) * self.A

    def interf(self, p, S):
        if self.rule == 'none':
            return jnp.zeros_like(S)
        if self.signed:
            W = L1.view_signed(S)
            V = W if self.view == 'lin' else jnp.concatenate([relu(W), relu(-W)])
        else:
            W = L1.view_dual(S)
            V = W if self.view == 'lin' else relu(W)
        G = jnp.einsum('ic,c...->i...', self.alpha(p), V)
        if self.has_beta:
            G = G + jnp.einsum('ijk,j...,k...->i...', p['beta'] * self.B, V, V)
        if self.has_a:
            G = G + W * jnp.einsum('ij,j...->i...', p['a'] * self.A, W)
        return L1.fold_signed(G) if self.signed else L1.fold_dual(G)

    def cell2face(self, p, f):
        D = self.D
        fq = [jnp.roll(f, -1, axis=a + 1) for a in range(D)]
        if self.signed:
            return jnp.stack([jnp.tensordot(p['kap'], f - fq[a], 1) for a in range(D)])
        plus = [p['b'] + jnp.tensordot(p['ka'], f, 1) + jnp.tensordot(p['kb'], fq[a], 1) for a in range(D)]
        minus = [p['b'] + jnp.tensordot(p['ka'], fq[a], 1) + jnp.tensordot(p['kb'], f, 1) for a in range(D)]
        return jnp.stack(plus + minus)

    def prog(self, p, X):
        D = self.D
        Mx = jnp.stack([X + jnp.roll(X, -1, axis=a + 1) for a in range(D)], axis=1)     # [K, D, *shape]
        if not self.signed:
            Mx = jnp.concatenate([Mx, Mx], axis=1)
        return p['theta'] + jnp.sum(p['gam'] * Mx, axis=0)

    def transport(self, S, H):
        D = self.D
        if self.signed:
            gp, gm = relu(S), relu(-S)
        else:
            gp, gm = relu(S[:D]), relu(S[D:])
        O = jnp.stack([x for a in range(D) for x in (gp[a], jnp.roll(gm[a], 1, axis=a))])
        pi = O / jnp.maximum(1.0, O.sum(0))
        f = pi * H
        Hn = H - f.sum(0)
        for a in range(D):
            Hn = Hn + jnp.roll(f[2 * a + 1], -1, axis=a) + jnp.roll(f[2 * a], 1, axis=a)
        return Hn

    def conv7(self, p, f, fm):
        D = self.D
        nb = [f]
        for a in range(D):
            nb.append(jnp.roll(f, -1, axis=a + 1) * fm[a])
            nb.append(jnp.roll(f, 1, axis=a + 1) * jnp.roll(fm[a], 1, axis=a))
        return jnp.einsum('mcs,sc...->m...', p['wz'], jnp.stack(nb)) + p['bz'].reshape((-1,) + (1,) * D)

    def mlp(self, p, inp):
        D = self.D
        h = lax.conv_general_dilated(inp[None], p['w1'], (1,) * D, 'SAME')[0]
        h = relu(h + p['b1'].reshape((-1,) + (1,) * D))
        return jnp.einsum('oh,h...->o...', p['w2'], h) + p['b2'].reshape((-1,) + (1,) * D)

    # ------------------------------------------------------------------ one step
    def step(self, p, st, X, inj, cm, fm, key, sigma):
        S, H, Z = st
        D, rho = self.D, self.rho
        k1, k2 = jax.random.split(key)
        if self.faces:
            fmS = fm if self.signed else jnp.concatenate([fm, fm])
            if self.kind == 'F':
                feats = jnp.concatenate([inj[None], X])
            else:
                H = H + inj
                feats = {'T': lambda: jnp.concatenate([H[None], X]), 'Tstatic': lambda: X,
                         'Tstateless': lambda: jnp.concatenate([H[None], X, Z])}[self.kind]()
            pre = self.cell2face(p, feats)
            if self.program:
                pre = pre + self.prog(p, X)
            noise = sigma * jax.random.normal(k1, S.shape)
            if self.kind in ('T', 'F'):
                Sn = fmS * ((1 - rho) * S + rho * jnp.tanh(pre + self.interf(p, S)) + noise)
                gate_S = S
            else:
                Sn = fmS * (jnp.tanh(pre) + noise)
                gate_S = Sn
            Hn = self.transport(gate_S, H) if self.kind != 'F' else H
            if self.kind == 'Tstateless':
                Zn = cm * ((1 - rho) * Z + rho * jnp.tanh(self.conv7(p, feats, fm)) + sigma * jax.random.normal(k2, Z.shape))
            else:
                Zn = Z
            return Sn, Hn, Zn
        extra = [X, cm[None]] + ([p['emb']] if self.emb else [])
        if self.kind == 'NCA':
            Zi = Z.at[0].add(inj)
            out = self.mlp(p, jnp.concatenate([Zi] + extra))
            return S, H, cm * (Zi + out + sigma * jax.random.normal(k2, Z.shape))
        H = H + inj                                                            # cNCA
        out = self.mlp(p, jnp.concatenate([Z, H[None]] + extra))
        Zn = cm * (Z + out[:self.M] + sigma * jax.random.normal(k2, Z.shape))
        eA = jnp.exp(jnp.clip(out[self.M], -10.0, 10.0)) * cm
        tot = eA
        for a in range(D):
            tot = tot + jnp.roll(eA, -1, axis=a) * fm[a] + jnp.roll(eA, 1, axis=a) * jnp.roll(fm[a], 1, axis=a)
        r = jnp.where(tot > 0, H / jnp.where(tot > 0, tot, 1.0), 0.0)
        acc = r
        for a in range(D):
            acc = acc + jnp.roll(r, -1, axis=a) * fm[a] + jnp.roll(r, 1, axis=a) * jnp.roll(fm[a], 1, axis=a)
        return S, eA * acc, Zn

    def read(self, p, st):
        S, H, Z = st
        if self.kind == 'NCA':
            return Z[0]
        if self.kind == 'F':
            return -p['cout'] * L1.view_signed(S).sum(0)
        return H

    def rollout(self, p, X, inj, cm, R, key, sigma=0.0):
        T = inj.shape[0]
        fm = face_masks(cm, self.edge)
        nS = self.nstate if self.faces else 0
        nZ = self.M if self.kind in ('Tstateless', 'NCA', 'cNCA') else 0
        st0 = (jnp.zeros((nS,) + self.shape), jnp.zeros(self.shape), jnp.zeros((nZ,) + self.shape))

        def f(st, inp):
            st2 = self.step(p, st, X, inp[0], cm, fm, inp[1], sigma)
            return st2, jnp.tensordot(R, self.read(p, st2), self.D)

        stT, Y = lax.scan(f, st0, (inj, jax.random.split(key, T)))
        return Y, stT

    def label(self):
        if self.kind == 'T':
            return f"T-{self.gates}-{self.rule}" + ('-iso' if self.iso else '')
        if self.kind in ('Tstatic', 'Tstateless'):
            return f"{self.kind}-{self.gates}" + (f"-M{self.M}" if self.kind == 'Tstateless' else '')
        if self.kind == 'F':
            return 'CIN-F2'
        return f"{self.kind}-M{self.M}-H{self.hidden}"


# ---------------------------------------------------------------------------- tasks
def _pack(shape, N, T, K, n_out):
    return {'X': np.zeros((N, K) + shape, np.float32), 'inj': np.zeros((N, T) + shape, np.float32),
            'cm': np.ones((N,) + shape, np.float32), 'R': np.zeros((N, n_out) + shape, np.float32),
            'tgt': np.zeros((N, n_out), np.float32), 'scale': np.ones(N, np.float32), 'w': np.zeros(T, np.float32)}


def gen_deliver(shape, N, seed, T=None, p_walls=(0.2, 0.45, 0.6), ksrc=(1, 2, 3), vrange=(0.5, 1.5)):
    """Random walls, random target, random sources with real values; label = sum of the values of the
    sources that are connected to the target through free cells. Output = content at the target."""
    rng = np.random.default_rng(seed)
    T = T or 6 * shape[0]
    d = _pack(shape, N, T, 1, 1)
    d['w'][-1] = 1.0
    d['all_conn'] = np.zeros(N, bool)
    d['any_conn'] = np.zeros(N, bool)
    s = 0
    while s < N:
        cm = rng.random(shape) > rng.choice(p_walls)
        free = np.argwhere(cm)
        k = int(rng.choice(ksrc))
        if len(free) < k + 1:
            continue
        pick = free[rng.choice(len(free), k + 1, replace=False)]
        tgt, srcs = tuple(pick[0]), [tuple(x) for x in pick[1:]]
        lab, _ = ndimage.label(cm)
        vals = rng.uniform(*vrange, k)
        conn = np.array([lab[c] == lab[tgt] for c in srcs])
        d['cm'][s] = cm
        d['X'][s, 0][tgt] = 1.0
        d['R'][s, 0][tgt] = 1.0
        for c, v in zip(srcs, vals):
            d['inj'][s, 0][c] += v
        d['tgt'][s, 0] = float((vals * conn).sum())
        d['scale'][s] = float(np.abs(vals).sum())
        d['all_conn'][s], d['any_conn'][s] = conn.all(), conn.any()
        s += 1
    return d


def gen_parity(n, held_out=()):
    """n-bit parity by routing one unit token; bits are static cell markers at the stage cells."""
    shape = (2 * n + 1, 2, 3)
    pats = [b for b in itertools.product((0, 1), repeat=n)]
    T = 5 * n + 4
    d = _pack(shape, len(pats), T, n, 2)
    d['w'][-2:] = 1.0
    for s, b in enumerate(pats):
        d['inj'][s, 0][(0, 0, 1)] = 1.0
        for k in range(n):
            v = 2.0 * b[k] - 1.0
            d['X'][s, k][(2 * k, 0, 1)] = v
            d['X'][s, k][(2 * k, 1, 1)] = v
        par = sum(b) % 2
        d['R'][s, 0][(2 * n, 0, 1)] = 1.0
        d['R'][s, 1][(2 * n, 1, 1)] = 1.0
        d['tgt'][s] = [1.0 - par, float(par)]
    d['held'] = np.array([b in held_out for b in pats])
    return d


def gen_multiply(N, seed, x1=(0.5, 1.5)):
    """Output cell must receive x1*x2: x1 is content at the source, x2 in [0,1] is a marker at the junction."""
    shape = (3, 2, 2)
    rng = np.random.default_rng(seed)
    T = 8
    d = _pack(shape, N, T, 1, 1)
    d['w'][-2:] = 1.0
    a, b = rng.uniform(*x1, N), rng.uniform(0, 1, N)
    for s in range(N):
        d['inj'][s, 0][(0, 0, 0)] = a[s]
        d['X'][s, 0][(1, 0, 0)] = b[s]
        d['R'][s, 0][(2, 0, 0)] = 1.0
        d['tgt'][s, 0] = a[s] * b[s]
        d['scale'][s] = a[s]
    return d


def gen_seqmem(N, seed, vrange=(0.5, 1.5)):
    """Three values arrive one after another at the same cell and must end up, in order, in three slots."""
    shape = (5, 2, 2)
    rng = np.random.default_rng(seed)
    T = 20
    d = _pack(shape, N, T, 1, 3)
    d['w'][-4:] = 1.0
    v = rng.uniform(*vrange, (N, 3))
    for s in range(N):
        for k in range(3):
            d['inj'][s, 4 * k][(0, 0, 0)] = v[s, k]
            d['R'][s, k][(k + 1, 1, 0)] = 1.0
        d['X'][s, 0][(0, 0, 0)] = 1.0
        d['tgt'][s] = v[s]
        d['scale'][s] = v[s].mean()
    return d


# ---------------------------------------------------------------------------- training / evaluation
TOL = 0.15
DKEYS = ('X', 'inj', 'cm', 'R', 'tgt', 'scale')


def train_multi(model, data, iters=400, batch=16, lrs=(0.01,), n_seeds=10, seed0=0, sigma=0.0, mask=None):
    """Adam with gradient-norm clipping, vmapped over seeds; one compiled update shared by all learning rates."""
    Dj = {k: jnp.asarray(data[k] if mask is None else data[k][mask]) for k in DKEYS}
    w = jnp.asarray(data['w'])
    N = Dj['X'].shape[0]
    full = N <= batch

    def loss_one(p, X, inj, cm, R, tgt, scale, key):
        Y, _ = model.rollout(p, X, inj, cm, R, key, sigma)
        err = ((Y - tgt[None]) / scale) ** 2
        return jnp.sum(jnp.mean(err, -1) * w) / jnp.sum(w)

    def loss_fn(p, key):
        k1, k2 = jax.random.split(key)
        idx = jnp.arange(N) if full else jax.random.randint(k1, (batch,), 0, N)
        keys = jax.random.split(k2, idx.shape[0])
        return jnp.mean(jax.vmap(lambda i, k: loss_one(p, *[Dj[q][i] for q in DKEYS], k))(idx, keys))

    b1, b2, eps = 0.9, 0.999, 1e-8

    def one_update(state, key, lr):
        p, m, v, i = state
        l, g = jax.value_and_grad(loss_fn)(p, key)
        gn = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g)))
        g = tmap(lambda x: jnp.nan_to_num(x * jnp.minimum(1.0, 1.0 / (gn + 1e-12))), g)
        i = i + 1.0
        m = tmap(lambda a, b: b1 * a + (1 - b1) * b, m, g)
        v = tmap(lambda a, b: b2 * a + (1 - b2) * b * b, v, g)
        p = tmap(lambda q, a, b: q - lr * (a / (1 - b1 ** i)) / (jnp.sqrt(b / (1 - b2 ** i)) + eps), p, m, v)
        return (p, m, v, i), l

    upd = jax.jit(jax.vmap(one_update, in_axes=(0, 0, None)))
    outs = []
    for lr in lrs:
        p = jax.vmap(model.init)(jax.random.split(jax.random.PRNGKey(seed0), n_seeds))
        zeros = tmap(jnp.zeros_like, p)
        state = (p, zeros, zeros, jnp.zeros(n_seeds))
        base = jax.random.PRNGKey(seed0 + 1000)
        curve = []
        for it in range(iters):
            state, l = upd(state, jax.random.split(jax.random.fold_in(base, it), n_seeds), lr)
            if it % 25 == 0 or it == iters - 1:
                curve.append([it] + [float(x) for x in np.asarray(l)])
        outs.append((state[0], curve))
    return outs


def train(model, data, iters=400, batch=16, lr=0.01, n_seeds=10, seed0=0, sigma=0.0, mask=None):
    return train_multi(model, data, iters, batch, (lr,), n_seeds, seed0, sigma, mask)[0]


def make_eval(model):
    def one(p, X, inj, cm, R, tgt, scale, key, sigma):
        Y, st = model.rollout(p, X, inj, cm, R, key, sigma)
        err = jnp.abs(Y[-1] - tgt) / scale
        return jnp.all(err <= TOL), jnp.mean(err)

    return jax.jit(jax.vmap(jax.vmap(one, in_axes=(None, 0, 0, 0, 0, 0, 0, 0, None)), in_axes=(0,) + (None,) * 8))


def evaluate(model, P, data, sigma=0.0, seed=7, chunk=128, mask=None, fn=None):
    """Returns per-seed success fraction, mean relative absolute error at the final step, and the success matrix."""
    f = fn or make_eval(model)
    sel = np.arange(len(data['X'])) if mask is None else np.where(mask)[0]
    oks, errs = [], []
    for s in range(0, len(sel), chunk):
        ix = sel[s:s + chunk]
        keys = jax.random.split(jax.random.PRNGKey(seed + s), len(ix))
        ok, er = f(P, *[jnp.asarray(data[q][ix]) for q in DKEYS], keys, sigma)
        oks.append(np.asarray(ok))
        errs.append(np.asarray(er))
    ok, er = np.concatenate(oks, 1), np.concatenate(errs, 1)
    return ok.mean(1), er.mean(1), ok


def save_params(tag, P):
    os.makedirs('p2_params', exist_ok=True)
    np.savez(f'p2_params/{tag}.npz', **{k: np.asarray(v) for k, v in P.items()})


def load_params(tag):
    return {k: jnp.asarray(v) for k, v in np.load(f'p2_params/{tag}.npz').items()}


def _mean_cols(okm, cols):
    return okm[:, cols].mean(1).tolist() if cols.any() else None


def info(model, p1):
    return {'model': model.label(), 'kind': model.kind, 'gates': model.gates, 'rule': model.rule, 'iso': model.iso,
            'program': model.program, 'macs_per_cell': model.macs_per_cell(),
            'state_floats_per_cell': model.state_floats_per_cell(), 'n_params': model.n_params(p1),
            'n_rule_params': model.n_rule_params(p1)}


# ---------------------------------------------------------------------------- hand-built solutions
def handbuilt_path_params(a=6.0, k=6.0):
    """CIN-T signed, rule R1 with cube-symmetric coefficients: 'outflow on another face of the cube pulls
    inflow through this face' (strength a) + 'the target marker pulls flow into the target' (strength k)."""
    return {'kap': jnp.array([0.0, -k]), 'aiso': jnp.array([-a, -a, 0.0, 0.0])}


def handbuilt_parity(n):
    """Static dual gates that depend on the bit markers: a token is routed over two rails; a 1-bit sends it
    through a crossing lane to the other rail. Returns (model, params, data)."""
    data = gen_parity(n)
    shape = (2 * n + 1, 2, 3)
    md = P2Model(shape, 'Tstatic', gates='dual', program=True, K=n)
    th = np.full((6,) + shape, -6.0, np.float32)
    gm = np.zeros((n, 6) + shape, np.float32)
    for k in range(n):
        x = 2 * k
        for r in (0, 1):
            th[(0, x, r, 1)] = 0.0;      gm[k][(0, x, r, 1)] = -6.0     # straight on if the bit is 0
            th[(0, x + 1, r, 1)] = 6.0                                  # passive rail segment
        th[(2, x, 0, 1)] = 0.0;          gm[k][(2, x, 0, 1)] = 6.0      # rail 0: up if the bit is 1
        th[(5, x, 1, 0)] = 0.0;          gm[k][(5, x, 1, 0)] = 6.0      # rail 1: down if the bit is 1
        th[(1, x, 0, 2)] = 6.0; th[(0, x, 1, 2)] = 6.0; th[(5, x + 1, 1, 1)] = 6.0   # upper crossing lane
        th[(4, x, 0, 0)] = 6.0; th[(0, x, 0, 0)] = 6.0; th[(2, x + 1, 0, 0)] = 6.0   # lower crossing lane
    p = {'ka': jnp.zeros(n), 'kb': jnp.zeros(n), 'b': jnp.array(0.0), 'theta': jnp.asarray(th), 'gam': jnp.asarray(gm)}
    return md, p, data


def run_handbuilt(out='p2_handbuilt.json'):
    R = {}
    one = lambda t: tmap(lambda x: x[None], t)
    # parity by token routing, n = 2..8, all 2^n inputs
    R['parity'] = {}
    for n in range(2, 9):
        md, p, data = handbuilt_parity(n)
        ok, er, _ = evaluate(md, one(p), data, chunk=256)
        R['parity'][str(n)] = {'patterns': len(data['X']), 'success_fraction': float(ok[0]), 'mean_abs_error': float(er[0]),
                               'cells': int(np.prod(md.shape)), 'steps': int(data['inj'].shape[1])}
    # multiplication by a ratio splitter with clamped gate values: junction sends x2 to A and 1-x2 to a dump cell
    md = P2Model((3, 2, 2), 'Tstatic', gates='dual', program=False, K=1)
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(200):
        x1, x2 = rng.uniform(-3, 3), rng.uniform(0, 1)
        S = np.zeros((6, 3, 2, 2), np.float32)
        S[(0, 0, 0, 0)] = 1.0            # source -> junction
        S[(0, 1, 0, 0)] = x2             # junction -> output A
        S[(1, 1, 0, 0)] = 1.0 - x2       # junction -> dump cell
        H = np.zeros((3, 2, 2), np.float32); H[0, 0, 0] = x1
        H = jnp.asarray(H)
        for _t in range(3):
            H = md.transport(jnp.asarray(S), H)
        errs.append(abs(float(H[2, 0, 0]) - x1 * x2))
    R['multiply_splitter'] = {'trials': 200, 'max_abs_error': float(np.max(errs)), 'x1_range': [-3, 3], 'x2_range': [0, 1]}
    # pathfinding / delivery with 2 hand-set numbers, zero learned parameters, several lattice sizes
    R['path'] = []
    p = handbuilt_path_params()
    for n, N in ((4, 256), (6, 256), (8, 128), (12, 64)):
        for Tm in (6, 12):
            data = gen_deliver((n, n, n), N, seed=100 + n, T=Tm * n)
            md = P2Model((n, n, n), 'T', gates='signed', rule='R1', iso=True, K=1)
            ok, er, okm = evaluate(md, one(p), data, chunk=64)
            R['path'].append({'n': n, 'T': Tm * n, 'samples': N, 'success_fraction': float(ok[0]), 'mean_rel_error': float(er[0]),
                              'success_all_connected': float(okm[0][data['all_conn']].mean()),
                              'success_none_connected': float(okm[0][~data['any_conn']].mean()) if (~data['any_conn']).any() else None,
                              'frac_all_connected': float(data['all_conn'].mean()), 'frac_none_connected': float((~data['any_conn']).mean())})
    json.dump(R, open(out, 'w'), indent=1)
    return R


# ---------------------------------------------------------------------------- experiment suites
G_SPECS = [dict(kind='T', rule='F1'), dict(kind='T', rule='F2'), dict(kind='T', rule='F3'),
           dict(kind='T', rule='R1'), dict(kind='T', rule='R1', iso=True), dict(kind='T', rule='R2'),
           dict(kind='T', gates='dual', rule='R1'), dict(kind='Tstatic'), dict(kind='Tstateless', M=3),
           dict(kind='NCA', M=4, hidden=8), dict(kind='cNCA', M=3, hidden=8), dict(kind='F', rule='F2')]
P_SPECS = [dict(kind='T', gates='dual', rule='none'), dict(kind='T', gates='dual', rule='R2'),
           dict(kind='Tstatic', gates='dual'), dict(kind='Tstateless', gates='dual', M=6),
           dict(kind='NCA', M=7, hidden=8), dict(kind='F', rule='F2')]
LRS = (0.02, 0.003)


def g_tests():
    c = lambda n: (n, n, n)
    return {'val_4': (gen_deliver(c(4), 256, 2), 0.0), 'big_6': (gen_deliver(c(6), 128, 3), 0.0),
            'big_8': (gen_deliver(c(8), 64, 4), 0.0), 'values_x3': (gen_deliver(c(4), 256, 5, vrange=(1.5, 4.5)), 0.0),
            'negative_values': (gen_deliver(c(4), 256, 6, vrange=(-1.5, -0.5)), 0.0),
            'sources_5': (gen_deliver(c(4), 256, 7, ksrc=(5,)), 0.0),
            'no_walls': (gen_deliver(c(4), 256, 8, p_walls=(0.0,)), 0.0),
            'noise_0.1': (gen_deliver(c(4), 256, 2), 0.1)}


def run_suiteG(part, out=None, n_seeds=10, iters=400, batch=16, specs=None):
    """Shared rule only (no per-face parameters); positions, walls and values are random in every sample."""
    out = out or f'p2_suiteG_part{part}.json'
    train_d = gen_deliver((4, 4, 4), 2048, 1)
    tests = g_tests()
    specs = specs or (G_SPECS[:6] if part == 0 else G_SPECS[6:])
    R = []
    for spec in specs:
        t0 = time.time()
        md = P2Model((4, 4, 4), K=1, **spec)
        ev = {(4, 4, 4): (md, make_eval(md))}
        rec = info(md, md.init(jax.random.PRNGKey(0)))
        rec.update(task='deliver', lrs={}, iters=iters, batch=batch, n_seeds=n_seeds)
        best = None
        for lr, (P, curve) in zip(LRS, train_multi(md, train_d, iters, batch, LRS, n_seeds)):
            ok, er, _ = evaluate(md, P, tests['val_4'][0], chunk=64, fn=ev[(4, 4, 4)][1])
            rec['lrs'][str(lr)] = {'val_success': ok.tolist(), 'val_rel_error': er.tolist(), 'loss_curve': curve}
            if best is None or ok.mean() > best[0]:
                best = (ok.mean(), lr, P)
        rec['best_lr'] = best[1]
        save_params('G_' + rec['model'], best[2])
        rec['tests'] = {}
        for name, (data, sig) in tests.items():
            shape = data['cm'].shape[1:]
            if shape not in ev:
                m2 = P2Model(shape, K=1, **spec)
                ev[shape] = (m2, make_eval(m2))
            ok, er, okm = evaluate(ev[shape][0], best[2], data, sigma=sig, chunk=64, fn=ev[shape][1])
            rec['tests'][name] = {'success': ok.tolist(), 'rel_error': er.tolist(),
                                  'success_all_connected': _mean_cols(okm, data['all_conn']),
                                  'success_none_connected': _mean_cols(okm, ~data['any_conn'])}
        rec['seconds'] = round(time.time() - t0, 1)
        R.append(rec)
        json.dump(R, open(out, 'w'), indent=1)
        print(rec['model'], 'lr', rec['best_lr'], {k: round(float(np.mean(v['success'])), 3) for k, v in rec['tests'].items()},
              'solved_val', int(sum(x >= 0.9 for x in rec['tests']['val_4']['success'])), 't', rec['seconds'], flush=True)
    return R


def p_tasks():
    par3 = gen_parity(3, held_out=((1, 0, 1), (0, 1, 0)))
    x2 = gen_parity(2)
    return {'xor': dict(K=2, train=x2, mask=None, tests={'all_patterns': (x2, None, 0.0), 'noise_0.1': (x2, None, 0.1)}),
            'parity3': dict(K=3, train=par3, mask=~par3['held'],
                            tests={'train_patterns': (par3, ~par3['held'], 0.0), 'held_out': (par3, par3['held'], 0.0)}),
            'multiply': dict(K=1, train=gen_multiply(1024, 1), mask=None,
                             tests={'in_range': (gen_multiply(256, 2), None, 0.0),
                                    'x1_1.5to3': (gen_multiply(256, 3, x1=(1.5, 3.0)), None, 0.0)}),
            'seqmem': dict(K=1, train=gen_seqmem(1024, 1), mask=None,
                           tests={'in_range': (gen_seqmem(256, 2), None, 0.0),
                                  'values_1.5to3': (gen_seqmem(256, 3, vrange=(1.5, 3.0)), None, 0.0)})}


def run_suiteP(part, out=None, n_seeds=10, iters=400, batch=16, names=None, specs=None):
    """Fixed layouts; per-face (or per-cell) parameters are allowed and act as a stored program."""
    out = out or f'p2_suiteP_part{part}.json'
    tasks = p_tasks()
    names = names or (('xor', 'parity3') if part == 0 else ('multiply', 'seqmem'))
    R = []
    for tk in names:
        t = tasks[tk]
        shape = t['train']['cm'].shape[1:]
        for spec in (specs or P_SPECS):
            t0 = time.time()
            md = P2Model(shape, K=t['K'], program=True, **spec)
            fn = make_eval(md)
            rec = info(md, md.init(jax.random.PRNGKey(0)))
            rec.update(task=tk, lrs={}, iters=iters, batch=batch, n_seeds=n_seeds)
            vname = next(iter(t['tests']))
            vd, vm, _ = t['tests'][vname]
            best = None
            for lr, (P, curve) in zip(LRS, train_multi(md, t['train'], iters, batch, LRS, n_seeds, mask=t['mask'])):
                ok, er, _ = evaluate(md, P, vd, mask=vm, fn=fn)
                rec['lrs'][str(lr)] = {'val_success': ok.tolist(), 'val_rel_error': er.tolist(), 'loss_curve': curve}
                if best is None or ok.mean() > best[0]:
                    best = (ok.mean(), lr, P)
            rec['best_lr'] = best[1]
            save_params(f"P_{tk}_{rec['model']}", best[2])
            rec['tests'] = {}
            for name, (data, mk, sig) in t['tests'].items():
                ok, er, _ = evaluate(md, best[2], data, sigma=sig, mask=mk, fn=fn)
                rec['tests'][name] = {'success': ok.tolist(), 'rel_error': er.tolist()}
            rec['seconds'] = round(time.time() - t0, 1)
            R.append(rec)
            json.dump(R, open(out, 'w'), indent=1)
            print(tk, rec['model'], 'lr', rec['best_lr'],
                  {k: (round(float(np.mean(v['success'])), 3), int(sum(x >= 0.9 for x in v['success']))) for k, v in rec['tests'].items()},
                  't', rec['seconds'], flush=True)
    return R


def run_hier(out='p2_hier.json'):
    """Hop counts in an explicit multi-scale lattice: level-l cubes of side 2^l, six same-level faces each,
    plus a link between every cube and the coarser cube that contains it. Graph analysis only (no dynamics)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    R = []
    for Lv in (2, 3, 4, 5):
        n = 2 ** Lv
        for top_side in (1, 2):
            levels = [l for l in range(Lv + 1) if n // 2 ** l >= top_side]
            off, tot = {}, 0
            for l in levels:
                m = n // 2 ** l
                off[l] = tot
                tot += m ** 3
            rows, cols = [], []
            n_face = n_vert = 0
            for l in levels:
                m = n // 2 ** l
                idx = np.arange(m ** 3).reshape(m, m, m) + off[l]
                for a in range(3):
                    sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3
                    sl0[a] = slice(0, m - 1); sl1[a] = slice(1, m)
                    u, v = idx[tuple(sl0)].ravel(), idx[tuple(sl1)].ravel()
                    rows += [u, v]; cols += [v, u]; n_face += len(u)
                if l + 1 in off:
                    par = (np.arange(m // 2) .repeat(2))
                    pidx = (np.arange((m // 2) ** 3).reshape(m // 2, m // 2, m // 2) + off[l + 1])[np.ix_(par, par, par)]
                    u, v = idx.ravel(), pidx.ravel()
                    rows += [u, v]; cols += [v, u]; n_vert += len(u)
            rows, cols = np.concatenate(rows), np.concatenate(cols)
            G = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(tot, tot)).tocsr()
            d = dijkstra(G, unweighted=True, indices=0)[:n ** 3]
            R.append({'n': n, 'cells_finest': n ** 3, 'coarsest_side': top_side, 'cells_total': tot,
                      'cell_overhead': tot / n ** 3, 'same_level_faces': n_face, 'vertical_links': n_vert,
                      'flat_eccentricity_cells': 3 * (n - 1), 'hier_eccentricity_cells': int(d.max()),
                      'hier_mean_distance': float(d.mean()), 'flat_mean_distance': float(1.5 * (n - 1))})
    json.dump(R, open(out, 'w'), indent=1)
    return R


def run_timing(out='p2_timing.json', sizes=(8, 16, 32)):
    """Measured wall time per cell-step of the jitted dense update (CPU), next to the analytic MAC count."""
    R = []
    for n in sizes:
        for spec in G_SPECS:
            md = P2Model((n, n, n), K=1, **spec)
            p = md.init(jax.random.PRNGKey(0))
            data = gen_deliver((n, n, n), 1, 9, T=20)
            args = [jnp.asarray(data[q][0]) for q in ('X', 'inj', 'cm', 'R')]
            f = jax.jit(lambda pp: md.rollout(pp, *args, jax.random.PRNGKey(0))[0])
            f(p).block_until_ready()
            best = 1e9
            for _ in range(5):
                t1 = time.perf_counter(); f(p).block_until_ready(); best = min(best, time.perf_counter() - t1)
            ns = best / 20 / n ** 3 * 1e9
            R.append({'model': md.label(), 'n': n, 'macs_per_cell': md.macs_per_cell(), 'ns_per_cell_step': ns,
                      'ns_per_mac': ns / md.macs_per_cell(), 'state_floats_per_cell': md.state_floats_per_cell(),
                      'n_rule_params': md.n_rule_params(p)})
    json.dump(R, open(out, 'w'), indent=1)
    return R


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'handbuilt'
    if what == 'handbuilt':
        run_handbuilt()
    elif what == 'suiteG':
        run_suiteG(0, iters=800); run_suiteG(1, iters=800)
    elif what == 'suiteP':
        run_suiteP(0, iters=1000); run_suiteP(1, iters=1000)
    elif what == 'hier':
        run_hier(); run_timing()
