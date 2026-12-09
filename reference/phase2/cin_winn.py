"""cin_winn.py -- R5: WINN-Dynamic as a recurrent network with a dynamic synapse matrix (JAX, CPU).

Task: associative retrieval. K key-value pairs arrive one per step, then a query key; output the value.
Models
  rnn    h' = tanh(W h + U x + b)
  fw     fast weights (Ba et al. 2016, one inner step, no layer norm):
         h1 = tanh(z), h' = tanh(z + S h1), S' = lam S + eta h' h'^T,  z = W h + U x + b
  winn   fw + interference between synapses that share a neuron (S' gets an extra term I(S)):
         add   I_ij = a (sum_k S_ik - S_ij)/H + b (sum_k S_kj - S_ij)/H            (additive, F1-like)
         mul   I_ij = S_ij [a (sum_k S_ik - S_ij) + b (sum_k S_kj - S_ij)]/H        (multiplicative, F0-like)
         pair  I_ij = c (S S)_ij / H                                                (pair product, F2-like)
  mlp    one hidden layer on the flattened sequence (fixed length only)
Usage: python cin_winn.py
"""
import json, sys, time
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

tmap = jax.tree_util.tree_map
NK, NV, KMAX = 8, 4, 4
DIN = NK + NV + 1


def gen_assoc(N, Ks, seed, length=None):
    rng = np.random.default_rng(seed)
    length = length or max(Ks) + 1
    X = np.zeros((N, length, DIN), np.float32)
    y = np.zeros(N, np.int32)
    for s in range(N):
        K = int(rng.choice(Ks))
        keys = rng.choice(NK, K, replace=False)
        vals = rng.integers(0, NV, K)
        off = length - (K + 1)
        for t in range(K):
            X[s, off + t, keys[t]] = 1.0
            X[s, off + t, NK + vals[t]] = 1.0
        q = int(rng.integers(0, K))
        X[s, -1, keys[q]] = 1.0
        X[s, -1, -1] = 1.0
        y[s] = vals[q]
    return X, y


class Net:
    def __init__(self, kind, H, interf='none', length=KMAX + 1):
        self.kind, self.H, self.interf, self.length = kind, H, interf, length

    def label(self):
        return {'rnn': f'RNN-H{self.H}', 'fw': f'FastWeights-H{self.H}', 'mlp': f'MLP-H{self.H}',
                'winn': f'WINN-{self.interf}-H{self.H}'}[self.kind]

    def init(self, key):
        k = jax.random.split(key, 6)
        H = self.H
        if self.kind == 'mlp':
            d = self.length * DIN
            return {'W1': jax.random.normal(k[0], (H, d)) / np.sqrt(d), 'b1': jnp.zeros(H),
                    'V': jax.random.normal(k[1], (NV, H)) / np.sqrt(H), 'c': jnp.zeros(NV)}
        p = {'W': 0.5 * jax.random.normal(k[0], (H, H)) / np.sqrt(H), 'U': jax.random.normal(k[1], (H, DIN)) / np.sqrt(DIN),
             'b': jnp.zeros(H), 'V': jax.random.normal(k[2], (NV, H)) / np.sqrt(H), 'c': jnp.zeros(NV)}
        if self.kind in ('fw', 'winn'):
            p['lam'] = jnp.array(2.0)       # sigmoid -> 0.88
            p['eta'] = jnp.array(0.5)
        if self.kind == 'winn':
            p['g'] = jnp.zeros(2 if self.interf in ('add', 'mul') else 1)
        return p

    def n_params(self):
        return int(sum(np.prod(v.shape) for v in jax.tree_util.tree_leaves(self.init(jax.random.PRNGKey(0)))))

    def macs_per_step(self):
        H = self.H
        if self.kind == 'mlp':
            return (self.length * DIN * H + H * NV) / self.length
        m = H * H + H * DIN
        if self.kind in ('fw', 'winn'):
            m += 3 * H * H
        if self.kind == 'winn':
            m += {'add': 2 * H * H, 'mul': 3 * H * H, 'pair': H ** 3}[self.interf]
        return m

    def interference(self, p, S):
        H = self.H
        if self.interf == 'pair':
            return p['g'][0] * (S @ S) / H
        row = S.sum(1, keepdims=True) - S
        col = S.sum(0, keepdims=True) - S
        I = (p['g'][0] * row + p['g'][1] * col) / H
        return I if self.interf == 'add' else S * I

    def forward(self, p, X):
        if self.kind == 'mlp':
            return p['V'] @ jnp.tanh(p['W1'] @ X.reshape(-1) + p['b1']) + p['c']
        H = self.H

        def step(c, x):
            h, S = c
            z = p['W'] @ h + p['U'] @ x + p['b']
            if self.kind == 'rnn':
                return (jnp.tanh(z), S), 0.0
            h1 = jnp.tanh(z)
            h2 = jnp.tanh(z + S @ h1)
            Sn = jax.nn.sigmoid(p['lam']) * S + p['eta'] * jnp.outer(h2, h2)
            if self.kind == 'winn':
                Sn = Sn + self.interference(p, S)
            return (h2, jnp.clip(Sn, -10.0, 10.0)), 0.0

        (h, S), _ = lax.scan(step, (jnp.zeros(H), jnp.zeros((H, H))), X)
        return p['V'] @ h + p['c']


def train(net, X, y, iters, batch, lr, n_seeds, seed0=0):
    Xj, yj = jnp.asarray(X), jnp.asarray(y)

    def loss_fn(p, key):
        idx = jax.random.randint(key, (batch,), 0, Xj.shape[0])
        lg = jax.vmap(lambda x: net.forward(p, x))(Xj[idx])
        return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(lg), yj[idx][:, None], 1))

    b1, b2, eps = 0.9, 0.999, 1e-8

    def upd(state, key):
        p, m, v, i = state
        l, g = jax.value_and_grad(loss_fn)(p, key)
        gn = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g)))
        g = tmap(lambda x: jnp.nan_to_num(x * jnp.minimum(1.0, 1.0 / (gn + 1e-12))), g)
        i = i + 1.0
        m = tmap(lambda a, b: b1 * a + (1 - b1) * b, m, g)
        v = tmap(lambda a, b: b2 * a + (1 - b2) * b * b, v, g)
        p = tmap(lambda q, a, b: q - lr * (a / (1 - b1 ** i)) / (jnp.sqrt(b / (1 - b2 ** i)) + eps), p, m, v)
        return (p, m, v, i), l

    def run_chunk(state, keys):
        return lax.scan(lambda s, k: jax.vmap(upd)(s, jax.random.split(k, n_seeds)), state, keys)

    run_chunk = jax.jit(run_chunk)
    p = jax.vmap(net.init)(jax.random.split(jax.random.PRNGKey(seed0), n_seeds))
    z = tmap(jnp.zeros_like, p)
    state = (p, z, z, jnp.zeros(n_seeds))
    curve = []
    keys = jax.random.split(jax.random.PRNGKey(seed0 + 1000), iters)
    for s in range(0, iters, 100):
        state, l = run_chunk(state, keys[s:s + 100])
        curve.append([s + 100] + [float(x) for x in np.asarray(l[-1])])
    return state[0], curve


def accuracy(net, P, X, y):
    f = jax.jit(jax.vmap(lambda p: jnp.mean(jnp.argmax(jax.vmap(lambda x: net.forward(p, x))(jnp.asarray(X)), -1) == jnp.asarray(y))))
    return np.asarray(f(P))


SPECS = [('rnn', 20, 'none'), ('rnn', 37, 'none'), ('fw', 20, 'none'), ('winn', 20, 'add'), ('winn', 20, 'mul'),
         ('winn', 20, 'pair'), ('mlp', 11, 'none')]


def run(out='p2_winn.json', iters=2000, batch=64, n_seeds=10, lrs=(0.01, 0.003)):
    Xtr, ytr = gen_assoc(20000, (2, 3, 4), 1)
    tests = {'K4': gen_assoc(2000, (4,), 2), 'K2': gen_assoc(2000, (2,), 3, length=KMAX + 1),
             'K6_unseen_length': gen_assoc(2000, (6,), 4)}
    R = []
    for kind, H, interf in SPECS:
        t0 = time.time()
        net = Net(kind, H, interf)
        rec = {'model': net.label(), 'n_params': net.n_params(), 'macs_per_step': net.macs_per_step(), 'lrs': {}}
        best = None
        for lr in lrs:
            P, curve = train(net, Xtr, ytr, iters, batch, lr, n_seeds)
            acc = accuracy(net, P, *tests['K4'])
            rec['lrs'][str(lr)] = {'K4_accuracy': acc.tolist(), 'loss_curve': curve}
            if best is None or acc.mean() > best[0]:
                best = (acc.mean(), lr, P)
        rec['best_lr'] = best[1]
        rec['tests'] = {}
        for name, (X, y) in tests.items():
            if kind == 'mlp' and X.shape[1] != net.length:
                rec['tests'][name] = None
                continue
            rec['tests'][name] = accuracy(net, best[2], X, y).tolist()
        if kind == 'winn':
            rec['learned_g'] = np.asarray(best[2]['g']).tolist()
        rec['seconds'] = round(time.time() - t0, 1)
        R.append(rec)
        json.dump({'chance': 1.0 / NV, 'results': R}, open(out, 'w'), indent=1)
        print(rec['model'], 'params', rec['n_params'], 'macs', rec['macs_per_step'], 'lr', rec['best_lr'],
              {k: (None if v is None else (round(float(np.mean(v)), 3), int(sum(a >= 0.95 for a in v)))) for k, v in rec['tests'].items()},
              't', rec['seconds'], flush=True)
    return R


if __name__ == '__main__':
    run()
