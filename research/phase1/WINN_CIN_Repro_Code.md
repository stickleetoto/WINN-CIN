# WINN/CIN 후속 연구 재현 코드

아래 한 파일(`cin_lab.py`)이 모델, 과제, 실험, 요약표 생성을 모두 포함한다.

## 실행 환경

- Python 3.13.18, numpy 2.5.3, jax 0.12.1 (jaxlib 0.12.1), scipy 1.18.1, CPU 2코어
- 설치: `pip install jax`

## 실행

```
python cin_lab.py dynamics   # 실험 A~D (학습 없음), 약 16초
python cin_lab.py tasks      # 실험 E, G, H (학습), 약 17분
```

결과는 `results_dynamics.json`, `results_tasks_face.json`, `results_tasks_transport.json`, `results_relay_sweep.json`, `results_init_ablation.json`에 저장되고 `results_summary.md`가 생성된다.

## 주요 설정

| 항목 | 값 |
|---|---|
| 갱신 비율 ρ | 0.5 |
| 간섭 세기 λ | 1 |
| 계수 초기 척도 | 0.2 |
| θ 초기값 | N(0, 0.1²), T-dual은 평균 0.2 |
| 최적화 | Adam, 학습률 0.02, 400회, 기울기 노름 절단 1 |
| 시드 | 주 실험 8개, 거리 스윕과 초기화 실험 5개 |
| 입력 주입 크기 | 3.0 |
| 성공 기준 | 모든 출력이 목표의 ±50% 이내 |

과제별 격자 크기, T, 잡음, 배치는 코드의 `TASK_CFG`에 있다.

## cin_lab.py

```python
"""cin_lab.py -- WINN/CIN follow-up study: models and experiments (JAX, CPU).

Face-state lattice models on a D-dimensional cubic lattice (D = 3 by default).
State S[a, p] lives on the face shared by cell p and cell p + e_a.

Rules for the cell-level interference drive G_{p,i} (i = one of the 2D faces of cell p):
  F0   : G_i = w_i * sum_{j != i} a_ij w_j                      (original self-multiplicative form)
  F1   : G_i = sum_{j != i} alpha_ij w_j                        (additive baseline)
  F2   : F1 + sum_{j<k, j,k != i} beta_ijk w_j w_k              (target-excluded pair interference)
  F3   : F2 + F0                                                (pair interference + retention gain)
  NCA  : MLP rule on the 3^D stencil of all face channels       (generic NCA baseline)
Transport variant (CIN-T): cell content H[p] is moved through the faces by gates derived
from the face states (signed: one state per face; dual: two states per face).

Usage:  python cin_lab.py dynamics | tasks | all
"""
import itertools, json, math, sys, time
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

tmap = jax.tree_util.tree_map


# ----------------------------------------------------------------------------- lattice
def face_mask(shape, periodic):
    D = len(shape)
    m = np.ones((D,) + tuple(shape), np.float32)
    if not periodic:
        for a in range(D):
            idx = [slice(None)] * D
            idx[a] = shape[a] - 1
            m[(a,) + tuple(idx)] = 0.0
    return m


def interaction_masks(face_of):
    """A[i,j]=1 if channels i,j sit on different faces; B[i,j,k]=1 if j<k and i,j,k on 3 different faces."""
    f = np.asarray(face_of)
    C = len(f)
    A = (f[:, None] != f[None, :]).astype(np.float32)
    j = np.arange(C)
    B = ((j[None, :, None] < j[None, None, :])
         & (f[:, None, None] != f[None, :, None])
         & (f[:, None, None] != f[None, None, :])
         & (f[None, :, None] != f[None, None, :])).astype(np.float32)
    return A, B


def view_signed(S):
    """Cell view w_{p,i} (outflow positive). Channels: [+a0, -a0, +a1, -a1, ...]."""
    D = S.shape[0]
    return jnp.stack([x for a in range(D) for x in (S[a], -jnp.roll(S[a], 1, axis=a))])


def fold_signed(G):
    """Shared-face drive: 0.5 * [G_{p,+a} - G_{p+e_a,-a}]."""
    D = G.shape[0] // 2
    return jnp.stack([0.5 * (G[2 * a] - jnp.roll(G[2 * a + 1], -1, axis=a)) for a in range(D)])


def view_dual(S):
    """Dual faces: S[:D] = gate low->high, S[D:] = gate high->low. Channels: out(2D) then in(2D)."""
    D = S.shape[0] // 2
    out = [x for a in range(D) for x in (S[a], jnp.roll(S[D + a], 1, axis=a))]
    inn = [x for a in range(D) for x in (S[D + a], jnp.roll(S[a], 1, axis=a))]
    return jnp.stack(out + inn)


def fold_dual(G):
    nF = G.shape[0] // 2
    D = nF // 2
    plus = [0.5 * (G[2 * a] + jnp.roll(G[nF + 2 * a + 1], -1, axis=a)) for a in range(D)]
    minus = [0.5 * (G[nF + 2 * a] + jnp.roll(G[2 * a + 1], -1, axis=a)) for a in range(D)]
    return jnp.stack(plus + minus)


def cell_drive(p, W, A, B):
    G = jnp.zeros_like(W)
    if 'alpha' in p:
        G = G + jnp.einsum('ij,j...->i...', p['alpha'] * A, W)
    if 'beta' in p:
        G = G + jnp.einsum('ijk,j...,k...->i...', p['beta'] * B, W, W)
    if 'a' in p:
        G = G + W * jnp.einsum('ij,j...->i...', p['a'] * A, W)
    return G


# ----------------------------------------------------------------------------- model
class Model:
    def __init__(self, shape=(4, 4, 4), periodic=False, rule='F2', gates='signed',
                 transport=False, rho=0.5, dz=0.0, hidden=8, lam=1.0):
        self.shape = tuple(shape)
        self.D = len(shape)
        self.nF = 2 * self.D
        self.periodic = periodic
        self.rule = rule
        self.gates = gates
        self.transport = transport
        self.rho = rho
        self.dz = dz
        self.hidden = hidden
        self.lam = lam
        dual = gates == 'dual'
        self.nstate = self.D * (2 if dual else 1)
        self.C = self.nF * (2 if dual else 1)
        fm = face_mask(shape, periodic)
        self.mask = jnp.asarray(np.concatenate([fm] * (2 if dual else 1)))
        face_of = np.concatenate([np.arange(self.nF)] * (2 if dual else 1))
        A, B = interaction_masks(face_of)
        self.A, self.B = jnp.asarray(A), jnp.asarray(B)
        self.nA, self.nB = int(A.sum()), int(B.sum())
        self.npairs = int((B.sum(0) > 0).sum())

    # ---- parameters (learned) -------------------------------------------------
    def init(self, key, scale=0.2, theta_scale=0.1, theta_bias=0.0):
        k = jax.random.split(key, 8)
        nrm = jax.random.normal
        p = {'theta': theta_bias + theta_scale * nrm(k[0], (self.nstate,) + self.shape)}
        C = self.C
        if self.rule in ('F1', 'F2', 'F3'):
            p['alpha'] = scale * nrm(k[1], (C, C))
        if self.rule in ('F2', 'F3'):
            p['beta'] = scale * nrm(k[2], (C, C, C))
        if self.rule in ('F0', 'F3'):
            p['a'] = scale * nrm(k[3], (C, C))
        if self.rule == 'NCA':
            fan = self.nstate * 3 ** self.D
            p['w1'] = nrm(k[4], (self.hidden, self.nstate) + (3,) * self.D) / math.sqrt(fan)
            p['b1'] = jnp.zeros(self.hidden)
            p['w2'] = scale * nrm(k[5], (self.nstate, self.hidden))
            p['b2'] = jnp.zeros(self.nstate)
        if self.transport:
            p['kc'] = jnp.zeros(2)
        return p

    def n_params(self):
        n = {'theta': int(np.asarray(self.mask).sum())}
        if self.rule in ('F1', 'F2', 'F3'):
            n['alpha'] = self.nA
        if self.rule in ('F2', 'F3'):
            n['beta'] = self.nB
        if self.rule in ('F0', 'F3'):
            n['a'] = self.nA
        if self.rule == 'NCA':
            n['mlp'] = self.hidden * self.nstate * 3 ** self.D + self.hidden + self.nstate * self.hidden + self.nstate
        if self.transport:
            n['kc'] = 2 if self.gates == 'dual' else 1
        return n

    def macs_per_cell(self):
        """Multiply-accumulate count per cell per step (analytic cost model)."""
        f = 0
        if self.rule in ('F1', 'F2', 'F3'):
            f += self.nA
        if self.rule in ('F2', 'F3'):
            f += self.npairs + self.nB
        if self.rule in ('F0', 'F3'):
            f += self.nA + self.C
        if self.rule == 'NCA':
            f += self.hidden * self.nstate * 3 ** self.D + self.nstate * self.hidden
        if self.transport:
            f += 4 * self.nF
        return f

    # ---- dynamics ---------------------------------------------------------------
    def nca(self, p, S):
        D = self.D
        x = S[None]
        if self.periodic:
            x = jnp.pad(x, [(0, 0), (0, 0)] + [(1, 1)] * D, mode='wrap')
            pad = 'VALID'
        else:
            pad = 'SAME'
        h = lax.conv_general_dilated(x, p['w1'], (1,) * D, pad)[0]
        h = jnp.tanh(h + p['b1'].reshape((-1,) + (1,) * D))
        return jnp.einsum('oh,h...->o...', p['w2'], h) + p['b2'].reshape((-1,) + (1,) * D)

    def drive(self, p, S):
        if self.rule == 'NCA':
            return self.nca(p, S)
        if self.gates == 'dual':
            return fold_dual(cell_drive(p, view_dual(S), self.A, self.B))
        return fold_signed(cell_drive(p, view_signed(S), self.A, self.B))

    def gate_values(self, S):
        D = self.D
        if self.gates == 'dual':
            return jax.nn.relu(S[:D]), jax.nn.relu(S[D:])
        dz = self.dz
        return jax.nn.relu(S - dz) / (1 - dz), jax.nn.relu(-S - dz) / (1 - dz)

    def coupling(self, p, Hc):
        D = self.D
        Hq = [jnp.roll(Hc, -1, axis=a) for a in range(D)]
        if self.gates == 'dual':
            plus = [p['kc'][0] * Hc + p['kc'][1] * Hq[a] for a in range(D)]
            minus = [p['kc'][0] * Hq[a] + p['kc'][1] * Hc for a in range(D)]
            return jnp.stack(plus + minus)
        return jnp.stack([p['kc'][0] * (Hc - Hq[a]) for a in range(D)])

    def transport_step(self, S, Hc):
        D = self.D
        gp, gm = self.gate_values(S)
        O = jnp.stack([x for a in range(D) for x in (gp[a], jnp.roll(gm[a], 1, axis=a))])
        pi = O / jnp.maximum(1.0, O.sum(0))
        f = pi * Hc
        Hn = Hc - f.sum(0)
        for a in range(D):
            Hn = Hn + jnp.roll(f[2 * a + 1], -1, axis=a) + jnp.roll(f[2 * a], 1, axis=a)
        return Hn

    def step(self, p, S, Hc, U, noise, thresh=0.0):
        pre = p['theta'] + U + self.lam * self.drive(p, S)
        if self.transport:
            pre = pre + self.coupling(p, Hc)
        cand = self.mask * ((1 - self.rho) * S + self.rho * jnp.tanh(pre) + noise)
        dS = cand - S
        dS = jnp.where(jnp.abs(dS) >= thresh, dS, 0.0)
        Hn = self.transport_step(S, Hc) if self.transport else Hc
        return S + dS, Hn

    def rollout(self, p, U_pulse, U_const, H0, t_pulse, T, key, sigma=0.0, thresh=0.0, S0=None):
        S0 = jnp.zeros((self.nstate,) + self.shape) if S0 is None else S0
        keys = jax.random.split(key, T)

        def f(carry, inp):
            S, Hc = carry
            t, k = inp
            U = U_const + jnp.where(t < t_pulse, 1.0, 0.0) * U_pulse
            noise = sigma * jax.random.normal(k, S.shape)
            S2, H2 = self.step(p, S, Hc, U, noise, thresh)
            return (S2, H2), (S2, H2)

        _, (Ss, Hs) = lax.scan(f, (S0, H0), (jnp.arange(T), keys))
        return Ss, Hs


# ----------------------------------------------------------------------------- tasks
def make_task(name, model):
    """Input/output encoding of each task.

    Face models: inputs are additive injections u_e(t) on chosen faces, outputs are face states.
    Transport models: data enters as cell content H, control enters as gate injections u_e(t),
    outputs are cell contents.  Coordinates assume a lattice of side >= 4 ('relay' uses the full side).
    """
    sh, ns, D = model.shape, model.nstate, model.D
    n = sh[0]
    tr = model.transport
    t = {'name': name, 'tau': 1.0 if tr else 0.8, 'amp': 3.0, 'ctl_pulse': False}

    def basis(entries, k):
        b = np.zeros((k, ns) + sh, np.float32)
        for row, idx, val in entries:
            b[(row,) + idx] = val
        return b

    def cells(lst):
        b = np.zeros((len(lst),) + sh, np.float32)
        for r, c in enumerate(lst):
            b[(r,) + c] = 1.0
        return b

    ctl = (2, 2, 1, 2)            # control face: between cells (2,1,2) and (2,1,3), axis z
    ctl_entries = [(0, ctl, 1.0)] + ([(0, (D + 2, 2, 1, 2), -1.0)] if model.gates == 'dual' else [])
    if name == 'memory':          # write one bit, hold it at another site under state noise
        t.update(kind='hold', nx=1, nc=0, t_pulse=1, w_from=3)
        if tr:
            t.update(h0=cells([(1, 1, 1)]), pulse=basis([], 1), const=basis([], 0), read_cells=[(2, 2, 1)])
        else:
            t.update(h0=cells([(1, 1, 1)]) * 0, pulse=basis([(0, (0, 1, 1, 1), 1.0)], 1), const=basis([], 0),
                     read_faces=[(1, 2, 2, 1)])
    elif name == 'memory2':       # two bits held in two ADJACENT cells (transport models only)
        t.update(kind='hold', nx=2, nc=0, t_pulse=1, w_from=3)
        t.update(h0=cells([(0, 1, 1), (3, 1, 1)]), pulse=basis([], 2), const=basis([], 0),
                 read_cells=[(1, 1, 1), (2, 1, 1)])
    elif name in ('route', 'route_hold'):
        # deliver x to output A if c=+1, to output B if c=-1; 'route_hold': control is a 4-step
        # pulse and the delivered value must then be held without any input
        hold = name == 'route_hold'
        t.update(kind='route', nx=1, nc=1, t_pulse=4 if hold else 3, w_from=8 if hold else None, ctl_pulse=hold)
        if tr:
            t.update(h0=cells([(0, 1, 1)]), pulse=basis([], 1), const=basis(ctl_entries, 1),
                     read_cells=[(2, 2, 1), (2, 0, 1)])
        else:
            t.update(h0=cells([(0, 1, 1)]) * 0, pulse=basis([(0, (0, 0, 1, 1), 1.0)], 1),
                     const=basis([(0, ctl, 1.0)], 1), read_faces=[(1, 2, 1, 1), (1, 2, 0, 1)])
    elif name.startswith('relay'):   # carry one bit K hops along a fixed path (read at the last step)
        fpath = [(0, 0, 1, 1), (0, 1, 1, 1), (0, 2, 1, 1), (0, 3, 1, 1), (1, 4, 1, 1), (1, 4, 2, 1),
                 (1, 4, 3, 1), (2, 4, 4, 1), (2, 4, 4, 2), (2, 4, 4, 3), (0, 4, 4, 4)]
        cpath = [(0, 1, 1), (1, 1, 1), (2, 1, 1), (3, 1, 1), (4, 1, 1), (4, 2, 1), (4, 3, 1), (4, 4, 1),
                 (4, 4, 2), (4, 4, 3), (4, 4, 4), (5, 4, 4)]
        K = int(name[5:]) if len(name) > 5 else (11 if tr else 10)
        t.update(kind='hold', nx=1, nc=0, t_pulse=3, w_from=None, hops=K)
        if tr:
            t.update(h0=cells([cpath[0]]), pulse=basis([], 1), const=basis([], 0), read_cells=[cpath[K]])
        else:
            t.update(h0=cells([cpath[0]]) * 0, pulse=basis([(0, fpath[0], 1.0)], 1), const=basis([], 0),
                     read_faces=[fpath[K]])
    else:
        raise ValueError(name)
    rd = t.get('read_cells') if tr else t.get('read_faces')
    t['read'] = tuple(np.array(c) for c in zip(*rd))
    t['n_out'] = len(rd)
    return t


def build(model, task_name, T, sigma, batch):
    task = make_task(task_name, model)
    tau, amp = task['tau'], task['amp']
    pulse, const, h0 = jnp.asarray(task['pulse']), jnp.asarray(task['const']), jnp.asarray(task['h0'])
    read = task['read']
    w_from = T - 1 if task['w_from'] is None else task['w_from']

    def sample(key, B):
        if task['kind'] == 'route':
            rep = max(1, B // 4)
            xs = jnp.tile(jnp.array([[1.], [1.], [-1.], [-1.]]), (rep, 1))
            cs = jnp.tile(jnp.array([[1.], [-1.], [1.], [-1.]]), (rep, 1))
        else:
            xs = jnp.where(jax.random.bernoulli(key, 0.5, (B, task['nx'])), 1.0, -1.0)
            cs = jnp.zeros((B, 0))
        return xs, cs

    def targets(xs, cs):
        if task['kind'] == 'route':
            sel = jnp.concatenate([(cs > 0), (cs < 0)], axis=1).astype(jnp.float32)
            return tau * xs * sel
        return tau * xs

    def outputs(p, xs, cs, keys, Te, sig, thresh=0.0):
        def one(x, c, k):
            Up = amp * jnp.tensordot(x, pulse, 1)
            Uc = amp * jnp.tensordot(c, const, 1) if task['nc'] else jnp.zeros_like(Up)
            if task['ctl_pulse']:
                Up, Uc = Up + Uc, jnp.zeros_like(Up)
            H0 = jnp.tensordot(x, h0, 1)
            Ss, Hs = model.rollout(p, Up, Uc, H0, task['t_pulse'], Te, k, sig, thresh)
            src = Hs if model.transport else Ss
            return src[(slice(None),) + read], Ss
        return jax.vmap(one)(xs, cs, keys)

    def loss_fn(p, key):
        k1, k2 = jax.random.split(key)
        xs, cs = sample(k1, batch)
        Y, _ = outputs(p, xs, cs, jax.random.split(k2, xs.shape[0]), T, sigma)
        err = (Y - targets(xs, cs)[:, None, :]) ** 2
        per_t = jnp.mean(err, axis=(0, 2))
        w = (jnp.arange(T) >= w_from).astype(jnp.float32)
        return jnp.sum(per_t * w) / jnp.sum(w)

    return task, sample, targets, outputs, loss_fn


def cube_activity(model, changed):
    """changed: bool [..., nstate, *shape] -> fraction of cells with at least one changed face."""
    D = model.D
    nb = changed.ndim - D
    c = jnp.zeros(changed.shape[:-(D + 1)] + model.shape, bool)
    for s in range(model.nstate // D):
        for a in range(D):
            x = changed[..., s * D + a, *([slice(None)] * D)]
            c = c | x | jnp.roll(x, 1, axis=nb - 1 + a)
    return jnp.mean(c.astype(jnp.float32))


def train_eval(model, task_name, n_seeds=5, iters=300, T=16, sigma=0.0, batch=16, lr=0.02,
               T_long=None, seed0=0, eval_batch=64, thresholds=(0.0,), theta_bias=0.0, init_scale=0.2,
               verbose=True):
    t0 = time.time()
    task, sample, targets, outputs, loss_fn = build(model, task_name, T, sigma, batch)
    tau = task['tau']
    b1, b2, eps = 0.9, 0.999, 1e-8

    def one_update(state, key):
        p, m, v, i = state
        l, g = jax.value_and_grad(loss_fn)(p, key)
        gn = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g)))
        g = tmap(lambda x: x * jnp.minimum(1.0, 1.0 / (gn + 1e-12)), g)
        i = i + 1.0
        m = tmap(lambda a, b: b1 * a + (1 - b1) * b, m, g)
        v = tmap(lambda a, b: b2 * a + (1 - b2) * b * b, v, g)
        p = tmap(lambda q, a, b: q - lr * (a / (1 - b1 ** i)) / (jnp.sqrt(b / (1 - b2 ** i)) + eps), p, m, v)
        return (p, m, v, i), l

    upd = jax.jit(jax.vmap(one_update))
    keys0 = jax.random.split(jax.random.PRNGKey(seed0), n_seeds)
    p = jax.vmap(lambda k: model.init(k, scale=init_scale, theta_bias=theta_bias))(keys0)
    zeros = tmap(jnp.zeros_like, p)
    state = (p, zeros, zeros, jnp.zeros(n_seeds))
    base = jax.random.PRNGKey(seed0 + 1000)
    curve = []
    for it in range(iters):
        state, l = upd(state, jax.random.split(jax.random.fold_in(base, it), n_seeds))
        if it % 25 == 0 or it == iters - 1:
            curve.append([it] + [float(x) for x in np.asarray(l)])
    p = state[0]
    Te = T if T_long is None else T_long

    def eval_one(p, key, thresh):
        k1, k2 = jax.random.split(key)
        xs, cs = sample(k1, eval_batch)
        Y, Ss = outputs(p, xs, cs, jax.random.split(k2, xs.shape[0]), Te, sigma, thresh)
        tgt = targets(xs, cs)
        ok = lambda t: jnp.mean(jnp.all(jnp.abs(Y[:, t, :] - tgt) < 0.5 * tau, axis=-1))
        mse = jnp.mean((Y[:, T - 1, :] - tgt) ** 2)
        ch = jnp.abs(Ss[:, 1:] - Ss[:, :-1]) > 1e-3
        return ok(T - 1), ok(Te - 1), mse, jnp.mean(ch.astype(jnp.float32)), cube_activity(model, ch)

    ev = jax.jit(jax.vmap(eval_one, in_axes=(0, 0, None)))
    ekeys = jax.random.split(jax.random.PRNGKey(seed0 + 2000), n_seeds)
    res = {'task': task_name, 'rule': model.rule, 'gates': model.gates, 'transport': model.transport,
           'dz': model.dz, 'hidden': model.hidden if model.rule == 'NCA' else None,
           'T': T, 'T_long': Te, 'sigma': sigma, 'iters': iters, 'batch': batch, 'lr': lr,
           'n_seeds': n_seeds, 'init_scale': init_scale, 'theta_bias': theta_bias, 'params': model.n_params(), 'macs_per_cell': model.macs_per_cell(),
           'loss_curve': curve, 'eval': {}}
    for th in thresholds:
        a, b, c, d, e = [np.asarray(x) for x in ev(p, ekeys, th)]
        res['eval'][str(th)] = {'success_T': a.tolist(), 'success_Tlong': b.tolist(), 'mse_T': c.tolist(),
                                'face_update_frac': d.tolist(), 'active_cell_frac': e.tolist()}
    res['seconds'] = round(time.time() - t0, 1)
    if verbose:
        e0 = res['eval'][str(thresholds[0])]
        print(f"{task_name:8s} {label(model):14s} loss_end={np.mean(curve[-1][1:]):.4f} "
              f"succ_T={np.round(e0['success_T'], 2).tolist()} succ_Tlong={np.round(e0['success_Tlong'], 2).tolist()} "
              f"macs={res['macs_per_cell']} t={res['seconds']}s", flush=True)
    return res, p


def label(model):
    if model.transport:
        g = 'dual' if model.gates == 'dual' else ('signed-dz' if model.dz > 0 else 'signed')
        return f"T-{g}({model.rule})"
    return model.rule + (str(model.hidden) if model.rule == 'NCA' else '')


# ----------------------------------------------------------------------------- untrained dynamics
def normalized_params(model, key, gain, sym=False):
    """Random coefficients scaled so the sufficient contraction constant L equals `gain`."""
    p = model.init(key, scale=1.0, theta_scale=0.0)
    A, B = np.asarray(model.A), np.asarray(model.B)
    q = {k: np.asarray(v) for k, v in p.items()}
    if sym and 'alpha' in q:
        q['alpha'] = 0.5 * (q['alpha'] + q['alpha'].T)
    L = np.zeros(model.C)
    if 'alpha' in q:
        L += (np.abs(q['alpha']) * A).sum(1)
    if 'beta' in q:
        L += 2 * (np.abs(q['beta']) * B).sum((1, 2))
    if 'a' in q:
        L += 2 * (np.abs(q['a']) * A).sum(1)
    s = gain / L.max()
    for k in ('alpha', 'beta', 'a'):
        if k in q:
            q[k] = q[k] * s
    return {k: jnp.asarray(v) for k, v in q.items()}


def free_run(model, p, S0, n):
    Z = jnp.zeros_like(S0)
    H0 = jnp.zeros(model.shape)

    def f(S, _):
        S2, _h = model.step(p, S, H0, Z, Z)
        return S2, S2
    return lax.scan(f, S0, None, length=n)[1]


def line_graph_neighbors(X, mask):
    """X: 0/1 array [D,*shape]; returns faces sharing a cell with any face in X (numpy)."""
    D = X.shape[0]
    W = np.stack([x for a in range(D) for x in (X[a], np.roll(X[a], 1, axis=a))])
    tot = W.sum(0)
    G = tot[None] - W
    N = np.stack([G[2 * a] + np.roll(G[2 * a + 1], -1, axis=a) for a in range(D)])
    return ((N > 0) * mask).astype(np.float32)


def bfs_dist(start, mask):
    dist = np.full(mask.shape, -1, int)
    cur = np.zeros(mask.shape, np.float32)
    cur[start] = 1
    dist[start] = 0
    seen = cur.copy()
    d = 0
    while True:
        nxt = line_graph_neighbors(cur, mask) * (1 - seen)
        if nxt.sum() == 0:
            return dist
        d += 1
        dist[nxt > 0] = d
        seen = np.maximum(seen, nxt)
        cur = nxt


def oh_orbits():
    """Count orbits of coefficient index sets under the cube symmetry group (48 elements)."""
    dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    perms = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            g = []
            for d in dirs:
                v = [0, 0, 0]
                for ax in range(3):
                    v[perm[ax]] = sg[ax] * d[ax]
                g.append(dirs.index(tuple(v)))
            perms.append(tuple(g))
    perms = sorted(set(perms))

    def count(items, act):
        seen, n = set(), 0
        for it in items:
            if it in seen:
                continue
            n += 1
            for g in perms:
                seen.add(act(g, it))
        return n

    al = [(i, j) for i in range(6) for j in range(6) if i != j]
    be = [(i, j, k) for i in range(6) for j in range(6) for k in range(j + 1, 6) if i not in (j, k)]
    un = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    return {'group_size': len(perms),
            'alpha_orbits': count(al, lambda g, t: (g[t[0]], g[t[1]])),
            'beta_orbits': count(be, lambda g, t: (g[t[0]],) + tuple(sorted((g[t[1]], g[t[2]])))),
            'unordered_pair_orbits': count(un, lambda g, t: tuple(sorted((g[t[0]], g[t[1]])))),
            'n_alpha': len(al), 'n_beta': len(be), 'n_pairs': len(un)}


def run_dynamics(out='results_dynamics.json', seed=0):
    R = {}
    key = jax.random.PRNGKey(seed)
    # (0) counting and symmetry checks ------------------------------------------------
    cnt = {}
    for n in (4, 8, 10):
        m = face_mask((n, n, n), False)
        deg = sum(np.roll(m[a], 0) + np.roll(m[a], 1, axis=a) for a in range(3))
        cnt[str(n)] = {'E': int(m.sum()), 'E_formula': 3 * n * n * (n - 1), 'B': 6 * n * n,
                       'pairs_15N': 15 * n ** 3, 'active_pairs': int((deg * (deg - 1) / 2).sum()),
                       'full_cubes': int((deg == 6).sum())}
    R['counts'] = cnt
    R['oh_orbits'] = oh_orbits()

    # (A) perturbation propagation ---------------------------------------------------
    A = {}
    shape = (6, 6, 6)
    mask = face_mask(shape, True)
    start = (0, 3, 3, 3)
    dist = bfs_dist(start, mask)
    for rule in ('F0', 'F1', 'F2'):
        md = Model(shape, True, rule)
        for gain in (0.8, 2.0):
            for bg in (0.0, 0.5):
                p = normalized_params(md, jax.random.fold_in(key, 11), gain)
                p['theta'] = jnp.full((3,) + shape, bg)
                base = free_run(md, p, jnp.zeros((3,) + shape), 60)[-1]
                pert = base.at[start].add(0.5)
                tb = free_run(md, p, base, 12)
                tp = free_run(md, p, pert, 12)
                dlt = np.abs(np.asarray(tp - tb))
                reach = [int(dist[dlt[t] > 1e-7].max()) if (dlt[t] > 1e-7).any() else 0 for t in range(12)]
                nact = [int((dlt[t] > 1e-7).sum()) for t in range(12)]
                arr = {str(d): float(dlt[d - 1][dist == d].max()) for d in (1, 2, 4, 6)}
                A[f'{rule}|L={gain}|theta={bg}'] = {'reach_by_step': reach, 'faces_changed_by_step': nact,
                                                 'arrival_amplitude_at_distance': arr,
                                                 'max_dist_in_lattice': int(dist.max())}
    R['A_perturbation'] = A

    # (B) convergence / oscillation / multistability -------------------------------
    Bx = {}
    shape = (4, 4, 4)
    n_coef, n_init, n_run = 6, 8, 600
    for rule, sym, rho in (('F0', False, 0.5), ('F1', True, 0.5), ('F1', True, 1.0), ('F1', False, 0.5),
                           ('F2', False, 0.5)):
        md = Model(shape, True, rule, rho=rho)
        run = jax.jit(jax.vmap(lambda p, S0: free_run(md, p, S0, n_run)[-3:], in_axes=(None, 0)))
        run100 = jax.jit(lambda p, S: free_run(md, p, S, 100)[-1])
        jac0 = jax.jit(lambda p: jax.jacfwd(lambda s: md.step(p, s.reshape((3,) + shape), jnp.zeros(shape),
                                                              0.0, 0.0)[0].reshape(-1))(jnp.zeros(192)))
        for gain in (0.5, 0.9, 1.5, 3.0, 6.0, 12.0):
            cls = {'fixed': 0, 'period2': 0, 'other': 0}
            natt, at0, rho0, lyap = [], 0, [], []
            for c in range(n_coef):
                kc = jax.random.fold_in(key, 100 + c)
                p = normalized_params(md, kc, gain, sym=sym)
                S0 = jax.random.uniform(jax.random.fold_in(kc, 1), (n_init, 3) + shape, minval=-1, maxval=1)
                last = np.asarray(run(p, S0))
                d1 = np.abs(last[:, 2] - last[:, 1]).reshape(n_init, -1).max(1)
                d2 = np.abs(last[:, 2] - last[:, 0]).reshape(n_init, -1).max(1)
                fixed = d1 < 1e-5
                per2 = (~fixed) & (d2 < 1e-5)
                cls['fixed'] += int(fixed.sum())
                cls['period2'] += int(per2.sum())
                cls['other'] += int((~fixed & ~per2).sum())
                ends = last[fixed, 2].reshape(int(fixed.sum()), int(np.prod(last.shape[2:])))
                reps = []
                for e in ends:
                    if not any(np.abs(e - r).max() < 1e-3 for r in reps):
                        reps.append(e)
                natt.append(len(reps))
                at0 += int((np.abs(ends).max(1) < 1e-4).sum()) if len(ends) else 0
                rho0.append(float(np.abs(np.linalg.eigvals(np.asarray(jac0(p)))).max()))
                # divergence of two nearby trajectories started from the end state of init 0
                e0 = jnp.asarray(last[0, 2])
                e1 = e0 + 1e-6 * jax.random.normal(jax.random.fold_in(kc, 2), e0.shape)
                ta, tb = run100(p, e0), run100(p, e1)
                dd = float(jnp.abs(ta - tb).max())
                lyap.append(math.log(max(dd, 1e-30) / 1e-6) / 100)
            tot = n_coef * n_init
            Bx[f'{rule}{"-sym" if sym else ""}|rho={rho}|L={gain}'] = {
                'frac_fixed': cls['fixed'] / tot, 'frac_period2': cls['period2'] / tot,
                'frac_other': cls['other'] / tot, 'mean_distinct_fixed_points': float(np.mean(natt)),
                'max_distinct_fixed_points': int(max(natt)), 'frac_runs_ending_at_origin': at0 / tot,
                'spectral_radius_at_origin_mean': float(np.mean(rho0)),
                'contraction_bound': (1 - rho) + rho * gain,
                'divergence_rate_mean': float(np.mean(lyap)), 'divergence_rate_max': float(np.max(lyap))}
    R['B_attractors'] = Bx

    # neighbour-gated latch of the F0 self term: s' = (1-rho) s + rho tanh(g s)
    latch = {}
    for g in (0.5, 0.9, 1.1, 2.0, 4.0):
        s = 0.1
        for _ in range(400):
            s = 0.5 * s + 0.5 * math.tanh(g * s)
        latch[str(g)] = s
    R['B_latch_F0_selfgain'] = latch

    # (C) finite-time memory inside the contraction region ---------------------------
    Cx = {}
    L = 0.5
    for rho in (0.5, 0.1, 0.02):
        md = Model(shape, True, 'F2', rho=rho)
        p = normalized_params(md, jax.random.fold_in(key, 300), L)
        S0 = jax.random.uniform(jax.random.fold_in(key, 301), (3,) + shape, minval=-0.5, maxval=0.5)
        S1 = S0.at[(0, 1, 1, 1)].add(0.5)
        n = 1500
        d = np.abs(np.asarray(free_run(md, p, S0, n) - free_run(md, p, S1, n))).reshape(n, -1).max(1)
        kap, low = 1 - rho * (1 - L), (1 - rho) - rho * L
        hit = np.where(d < 1e-3)[0]
        rate = float(np.exp(np.polyfit(np.arange(20, 120), np.log(d[20:120]), 1)[0])) if d[119] > 0 else None
        Cx[f'rho={rho}'] = {'kappa_upper': kap, 'lower_rate': low,
                            'bound_holds_upper': bool(np.all(d <= 0.5 * kap ** np.arange(1, n + 1) * (1 + 1e-4) + 1e-7)),
                            'bound_holds_lower': bool(np.all(d[:200] >= 0.5 * low ** np.arange(1, 201) * (1 - 1e-4) - 1e-7)),
                            'measured_rate_steps20_120': rate,
                            'T_mem_measured_eps1e-3': int(hit[0]) + 1 if len(hit) else None,
                            'T_mem_upper_bound': math.log(500) / -math.log(kap),
                            'T_mem_lower_bound': math.log(500) / -math.log(low) if low > 0 else None,
                            'sep_at_T16': float(d[15]), 'sep_at_T64': float(d[63]), 'sep_at_T256': float(d[255])}
    R['C_contractive_memory'] = Cx

    # (D) geometry: steps needed to reach every face from a corner face -----------------
    Dx = {}
    for name, shp in (('2D 8x8 (N=64)', (8, 8)), ('3D 4^3 (N=64)', (4, 4, 4)),
                      ('2D 64x64 (N=4096)', (64, 64)), ('3D 16^3 (N=4096)', (16, 16, 16))):
        m = face_mask(shp, False)
        st = (0,) + (0,) * len(shp)
        dd = bfs_dist(st, m)
        Dd = len(shp)
        md = Model(shp, False, 'F2')
        Dx[name] = {'faces': int(m.sum()), 'eccentricity_from_corner_face': int(dd.max()),
                    'F2_macs_per_cell': md.macs_per_cell(), 'pairs_per_cell': Dd * (2 * Dd - 1),
                    'total_macs_to_cross': int(dd.max()) * md.macs_per_cell() * int(np.prod(shp))}
    R['D_geometry'] = Dx
    json.dump(R, open(out, 'w'), indent=1)
    return R


TASK_CFG = {  # task: (lattice side, T, sigma, batch, T_long, event thresholds)
    'memory':     (4, 16, 0.05, 16, 64, (0.0,)),
    'memory2':    (4, 16, 0.05, 16, 64, (0.0,)),
    'route':      (4, 10, 0.0, 4, None, (0.0, 0.001, 0.01, 0.05)),
    'route_hold': (4, 16, 0.02, 16, 64, (0.0,)),
    'relay':      (6, 14, 0.0, 4, None, (0.0, 0.001, 0.01, 0.05)),
}
FACE_MODELS = [('F0', {}), ('F1', {}), ('F2', {}), ('F3', {}), ('NCA', {'hidden': 2}), ('NCA', {'hidden': 8})]
TRANSPORT_MODELS = [({'rule': 'F1', 'transport': True}, 0.0),
                    ({'rule': 'F1', 'transport': True, 'dz': 0.2}, 0.0),
                    ({'rule': 'F1', 'transport': True, 'gates': 'dual'}, 0.2)]


def run_tasks(which='face', out=None, n_seeds=8, iters=400):
    R = []
    if which == 'face':
        jobs = [(dict(rule=r, **kw), 0.0, tk) for r, kw in FACE_MODELS
                for tk in ('memory', 'route', 'route_hold', 'relay')]
    else:
        jobs = [(kw, tb, tk) for kw, tb in TRANSPORT_MODELS
                for tk in ('memory', 'memory2', 'route', 'route_hold', 'relay')]
    for kw, tb, tk in jobs:
        n, T, sig, bs, Tl, th = TASK_CFG[tk]
        md = Model((n, n, n), False, **kw)
        R.append(train_eval(md, tk, n_seeds, iters, T=T, sigma=sig, batch=bs, T_long=Tl,
                            thresholds=th, theta_bias=tb)[0])
        json.dump(R, open(out or f'results_tasks_{which}.json', 'w'), indent=1)
    return R


def run_relay_sweep(out='results_relay_sweep.json', n_seeds=5, iters=400, hops=(2, 4, 6, 8)):
    """How far can a bit be carried by a learned local rule? (6^3 lattice, T = hops + 4)"""
    R = []
    specs = [(dict(rule='F1'), 0.0), (dict(rule='F2'), 0.0), (dict(rule='NCA', hidden=8), 0.0),
             (dict(rule='F1', transport=True), 0.0)]
    for kw, tb in specs:
        for K in hops:
            md = Model((6, 6, 6), False, **kw)
            R.append(train_eval(md, f'relay{K}', n_seeds, iters, T=K + 4, sigma=0.0, batch=4, theta_bias=tb)[0])
            R[-1]['hops'] = K
            json.dump(R, open(out, 'w'), indent=1)
    return R


def run_init_ablation(out='results_init_ablation.json', n_seeds=5):
    """Is the hop horizon of the pair rule an initialisation / training-length effect? (F2, 6^3)"""
    R = []
    for K, scale, iters in ((6, 0.5, 400), (6, 1.0, 400), (6, 0.2, 1200), (8, 0.5, 400), (8, 1.0, 400)):
        md = Model((6, 6, 6), False, 'F2')
        R.append(train_eval(md, f'relay{K}', n_seeds, iters, T=K + 4, sigma=0.0, batch=4, init_scale=scale)[0])
        R[-1]['hops'] = K
        json.dump(R, open(out, 'w'), indent=1)
    return R


def _lab(r):
    if r['transport']:
        return 'T-' + ('dual' if r['gates'] == 'dual' else ('signed-dz' if r['dz'] > 0 else 'signed'))
    return r['rule'] + (str(r['hidden']) if r['hidden'] else '')


def _solved(v):
    return sum(x >= 0.95 for x in v)


def _iters_to(r, thr=0.05):
    c = np.array(r['loss_curve'])
    its, ls = c[:, 0], c[:, 1:]
    first = [int(its[np.argmax(ls[:, s] < thr)]) if (ls[:, s] < thr).any() else None for s in range(ls.shape[1])]
    ok = [f for f in first if f is not None]
    return (int(np.median(ok)) if ok else None), len(ok)


def summarize(out='results_summary.md'):
    """Turn the result JSON files into Markdown tables (every number comes from the JSON files)."""
    import os
    L = ['# Result tables (generated by cin_lab.summarize)', '']
    D = json.load(open('results_dynamics.json'))
    L += ['## A. Perturbation propagation (periodic 6^3, no training)', '',
          '| rule | L | background theta | faces changed after 1/3/6 steps | arrival amplitude at distance 1 / 2 / 4 / 6 |',
          '|---|---|---|---|---|']
    for k, v in D['A_perturbation'].items():
        rule, Lg, th = k.split('|')
        n = v['faces_changed_by_step']
        a = v['arrival_amplitude_at_distance']
        L.append(f"| {rule} | {Lg[2:]} | {th[6:]} | {n[0]} / {n[2]} / {n[5]} | "
                 + ' / '.join(f"{a[d]:.1e}" for d in ('1', '2', '4', '6')) + ' |')
    L += ['', '## B. Attractors of the free dynamics (periodic 4^3, 6 coefficient draws x 8 initial states, 600 steps)', '',
          '| rule | rho | L | fixed point | period 2 | other | distinct fixed points (mean / max) | ends at origin | spectral radius at origin | sufficient bound |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for k, v in D['B_attractors'].items():
        rule, rho, Lg = k.split('|')
        L.append(f"| {rule} | {rho[4:]} | {Lg[2:]} | {v['frac_fixed']:.2f} | {v['frac_period2']:.2f} | {v['frac_other']:.2f} | "
                 f"{v['mean_distinct_fixed_points']:.2f} / {v['max_distinct_fixed_points']} | {v['frac_runs_ending_at_origin']:.2f} | "
                 f"{v['spectral_radius_at_origin_mean']:.3f} | {v['contraction_bound']:.2f} |")
    L += ['', 'F0 self-gain latch s <- 0.5 s + 0.5 tanh(g s), s(0)=0.1, value after 400 steps: '
          + ', '.join(f"g={g}: {s:.4f}" for g, s in D['B_latch_F0_selfgain'].items()), '']
    L += ['## C. Finite-time memory inside the contraction region (F2, L=0.5, periodic 4^3)', '',
          '| rho | upper rate kappa | lower rate | measured rate | steps until separation < 1e-3 (from 0.5) | lower bound | upper bound | separation at t=16 / 64 / 256 |',
          '|---|---|---|---|---|---|---|---|']
    for k, v in D['C_contractive_memory'].items():
        L.append(f"| {k[4:]} | {v['kappa_upper']:.3f} | {v['lower_rate']:.3f} | {v['measured_rate_steps20_120']:.4f} | "
                 f"{v['T_mem_measured_eps1e-3']} | {v['T_mem_lower_bound']:.1f} | {v['T_mem_upper_bound']:.1f} | "
                 f"{v['sep_at_T16']:.2e} / {v['sep_at_T64']:.2e} / {v['sep_at_T256']:.2e} |")
    L += ['', '## D. Geometry (zero boundary, F2 cost model)', '',
          '| lattice | faces | steps to reach every face from a corner face | pairs per cell | F2 MACs per cell | total MACs to cross |',
          '|---|---|---|---|---|---|']
    for k, v in D['D_geometry'].items():
        L.append(f"| {k} | {v['faces']} | {v['eccentricity_from_corner_face']} | {v['pairs_per_cell']} | "
                 f"{v['F2_macs_per_cell']} | {v['total_macs_to_cross']:,} |")
    R = []
    for f in ('results_tasks_face.json', 'results_tasks_transport.json'):
        if os.path.exists(f):
            R += json.load(open(f))
    tasks = ['memory', 'memory2', 'route', 'route_hold', 'relay']
    labs = []
    for r in R:
        if _lab(r) not in labs:
            labs.append(_lab(r))
    by = {(_lab(r), r['task']): r for r in R}
    L += ['', '## E. Trained tasks: seeds solved (success >= 0.95) at the training horizon T, and at 4T where applicable', '',
          '| model | learned params (rule + per-face bias) | MACs per cell | ' + ' | '.join(tasks) + ' |',
          '|---|---|---|' + '---|' * len(tasks)]
    for lb in labs:
        any_r = next(r for r in R if _lab(r) == lb)
        npar = any_r['params']
        rule_p = sum(v for k, v in npar.items() if k != 'theta')
        row = f"| {lb} | {rule_p} + {npar['theta']} | {any_r['macs_per_cell']} |"
        for tk in tasks:
            r = by.get((lb, tk))
            if r is None:
                row += ' not run |'
                continue
            e = r['eval']['0.0']
            s = f" {_solved(e['success_T'])}/{r['n_seeds']}"
            if r['T_long'] != r['T']:
                s += f" (4T: {_solved(e['success_Tlong'])}/{r['n_seeds']})"
            row += s + ' |'
        L.append(row)
    L += ['', 'Median iterations until training loss < 0.05 (logged every 25 iterations; seeds reaching it in brackets):', '',
          '| model | ' + ' | '.join(tasks) + ' |', '|---|' + '---|' * len(tasks)]
    for lb in labs:
        row = f"| {lb} |"
        for tk in tasks:
            r = by.get((lb, tk))
            if r is None:
                row += ' not run |'
            else:
                m, k = _iters_to(r)
                row += f" {m if m is not None else 'never'} [{k}/{r['n_seeds']}] |"
        L.append(row)
    L += ['', '## F. Event-driven emulation (updates smaller than the threshold are skipped), mean over seeds', '',
          '| model | task | threshold | mean success | face updates per step (fraction) | active cells per step (fraction) |',
          '|---|---|---|---|---|---|']
    for r in R:
        if len(r['eval']) > 1:
            for th, e in r['eval'].items():
                L.append(f"| {_lab(r)} | {r['task']} | {th} | {np.mean(e['success_T']):.2f} | "
                         f"{np.mean(e['face_update_frac']):.3f} | {np.mean(e['active_cell_frac']):.3f} |")
    if os.path.exists('results_relay_sweep.json'):
        S = json.load(open('results_relay_sweep.json'))
        hops = sorted({r['hops'] for r in S})
        L += ['', '## G. Relay distance sweep on 6^3 (seeds solved, T = hops + 4, 400 iterations)', '',
              '| model | ' + ' | '.join(f'{h} hops' for h in hops) + ' |', '|---|' + '---|' * len(hops)]
        ls = []
        for r in S:
            if _lab(r) not in ls:
                ls.append(_lab(r))
        for lb in ls:
            row = f"| {lb} |"
            for h in hops:
                r = next(x for x in S if _lab(x) == lb and x['hops'] == h)
                row += f" {_solved(r['eval']['0.0']['success_T'])}/{r['n_seeds']} |"
            L.append(row)
    if os.path.exists('results_init_ablation.json'):
        S = json.load(open('results_init_ablation.json'))
        L += ['', '## H. F2 relay: initial coefficient scale and training length', '',
              '| hops | init scale | iterations | seeds solved |', '|---|---|---|---|']
        for r in S:
            L.append(f"| {r['hops']} | {r['init_scale']} | {r['iters']} | {_solved(r['eval']['0.0']['success_T'])}/{r['n_seeds']} |")
    L.append('')
    open(out, 'w').write('\n'.join(L))
    return '\n'.join(L)


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('dynamics', 'all'):
        run_dynamics()
    if what in ('tasks', 'all'):
        run_tasks('face')
        run_tasks('transport')
        run_relay_sweep()
        run_init_ablation()
    summarize()

```
