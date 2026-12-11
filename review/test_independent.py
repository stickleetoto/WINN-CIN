"""Independent V1 tests (reviewer-written). Run: bash review/run.sh -m unittest review.test_independent -v
Compares src/face.py (torch) and reference/phase2/cin_p2.py (JAX) to review/ref_numpy.py and checks invariants."""
import unittest
import numpy as np
import torch

from review.ref_numpy import RefCIN
from src.face import IsoRule, face_mask
import src.common  # noqa: F401  (puts reference/phase2 on sys.path)

CUDA = torch.cuda.is_available()
CK = "reference/phase2/p2_params/G_T-signed-R1-iso.npz"


def random_case(rng, shape, K=1, wall_p=0.3, signed=True):
    free = (rng.random(shape) > wall_p).astype(np.float64)
    h = rng.normal(size=shape) * free if signed else rng.uniform(0.5, 1.5, shape) * free
    x = (rng.random((K,) + shape) > 0.8).astype(np.float64) * free
    return free, h, x


def torch_rollout(shape, aiso, kap, free, h, x, steps, device="cpu", dtype=torch.float64, warm_gates=None):
    D = len(shape)
    rule = IsoRule(D, x.shape[0]).to(device=device, dtype=dtype)
    with torch.no_grad():
        rule.aiso.copy_(torch.tensor(aiso))
        rule.kap.copy_(torch.tensor(kap))
        t = lambda a: torch.tensor(a, dtype=dtype, device=device)[None]
        valid = face_mask(t(free))
        gates = torch.zeros_like(valid) if warm_gates is None else t(warm_gates)
        mass = t(h)
        out = []
        for _ in range(steps):
            gates, mass = rule(gates, mass, t(x), valid)
            out.append((gates[0].cpu().double().numpy(), mass[0].cpu().double().numpy()))
    return out


def ref_rollout(shape, aiso, kap, free, h, x, steps):
    ref = RefCIN(shape, aiso, kap)
    mask = ref.face_mask(free)
    s = np.zeros((len(shape),) + tuple(shape))
    out = []
    for _ in range(steps):
        s, h = ref.step(s, h, x, mask)
        out.append((s.copy(), h.copy()))
    return out, mask


class EquivalenceTests(unittest.TestCase):
    """V1: mathematical equivalence across independent implementations."""

    def _compare(self, shape, aiso, kap, seed, steps=12, device="cpu", dtype=torch.float64, tol=1e-10):
        rng = np.random.default_rng(seed)
        free, h, x = random_case(rng, shape)
        ref, _ = ref_rollout(shape, aiso, kap, free, h, x, steps)
        tor = torch_rollout(shape, aiso, kap, free, h, x, steps, device, dtype)
        worst = 0.0
        for (rs, rh), (ts, th) in zip(ref, tor):
            worst = max(worst, np.abs(rs - ts).max(), np.abs(rh - th).max())
        self.assertLess(worst, tol, f"shape={shape} seed={seed} worst={worst}")
        return worst

    def test_3d_non_cubic_random_params_float64(self):
        rng = np.random.default_rng(0)
        for seed, shape in enumerate([(3, 4, 5), (2, 3, 2), (4, 4, 4), (1, 3, 4)]):
            aiso = rng.normal(size=4) * 3
            kap = rng.normal(size=2) * 2
            self._compare(shape, aiso, kap, seed)

    def test_3d_checkpoints_and_hand_rule(self):
        with np.load(CK, allow_pickle=False) as ck:
            params = [(ck["aiso"][i], ck["kap"][i]) for i in range(10)]
        params.append(([-6.0, -6.0, 0.0, 0.0], [0.0, -6.0]))
        for i, (a, k) in enumerate(params):
            self._compare((4, 4, 4), a, k, 100 + i, steps=24)

    def test_1d_and_2d_generalisation(self):
        rng = np.random.default_rng(1)
        for D, shape in ((1, (9,)), (2, (5, 6)), (2, (1, 7))):
            for seed in range(3):
                self._compare(shape, rng.normal(size=4) * 3, rng.normal(size=2), 200 + seed)

    @unittest.skipUnless(CUDA, "CUDA unavailable")
    def test_cuda_float32_vs_float64_reference(self):
        with np.load(CK, allow_pickle=False) as ck:
            a, k = ck["aiso"][0], ck["kap"][0]
        w = self._compare((4, 4, 4), a, k, 7, steps=48, device="cuda", dtype=torch.float32, tol=1e-4)
        print(f"\n  CUDA float32 vs float64 reference, 48 steps: max|diff|={w:.3e}")

    def test_jax_phase2_matches_reference(self):
        import jax
        import jax.numpy as jnp
        import cin_p2
        rng = np.random.default_rng(5)
        shape = (3, 4, 5)
        aiso, kap = rng.normal(size=4) * 3, rng.normal(size=2)
        free, h, x = random_case(rng, shape)
        ref, _ = ref_rollout(shape, aiso, kap, free, h, x, 10)
        model = cin_p2.P2Model(shape, rule="R1", iso=True)
        params = {"aiso": jnp.asarray(aiso, jnp.float32), "kap": jnp.asarray(kap, jnp.float32)}
        cm = jnp.asarray(free, jnp.float32)
        fm = cin_p2.face_masks(cm, model.edge)
        st = (jnp.zeros((3,) + shape), jnp.asarray(h, jnp.float32), jnp.zeros((0,) + shape))
        worst = 0.0
        for rs, rh in ref:
            st = model.step(params, st, jnp.asarray(x, jnp.float32), jnp.zeros(shape), cm, fm, jax.random.PRNGKey(0), 0.0)
            worst = max(worst, np.abs(np.asarray(st[0]) - rs).max(), np.abs(np.asarray(st[1]) - rh).max())
        self.assertLess(worst, 5e-5)


class InvariantTests(unittest.TestCase):
    """V1: conservation, boundary masks, synchrony, linearity, long-run stability."""

    def setUp(self):
        with np.load(CK, allow_pickle=False) as ck:
            self.params = [(ck["aiso"][i], ck["kap"][i]) for i in range(10)] + [([-6., -6., 0., 0.], [0., -6.])]

    def test_component_conservation_and_l1(self):
        from scipy import ndimage
        rng = np.random.default_rng(11)
        for i, (a, k) in enumerate(self.params):
            shape = (5, 5, 5)
            free, h, x = random_case(rng, shape, wall_p=0.45)
            lab, n = ndimage.label(free)
            out = torch_rollout(shape, a, k, free, h, x, 200)
            l1 = np.abs(h).sum()
            for s, m in out:
                for c in range(1, n + 1):
                    self.assertAlmostEqual(m[lab == c].sum(), h[lab == c].sum(), places=9)
                np.testing.assert_array_equal(m[free == 0], h[free == 0])  # wall content frozen
                self.assertLessEqual(np.abs(m).sum(), l1 + 1e-9)
                l1 = np.abs(m).sum()

    def test_gates_respect_masks_after_every_step(self):
        rng = np.random.default_rng(12)
        shape = (4, 5, 3)
        free, h, x = random_case(rng, shape)
        mask = RefCIN(shape, [0] * 4, [0, 0]).face_mask(free)
        for s, _ in torch_rollout(shape, [-6, -6, 0, 0], [0.3, -6], free, h, x, 30):
            self.assertEqual(np.abs(s * (1 - mask)).max(), 0.0)
            for a in range(3):  # last slab along each axis is a lattice boundary
                self.assertEqual(np.abs(np.take(s[a], -1, axis=a)).max(), 0.0)

    def test_no_wraparound_with_mass_on_boundary(self):
        # Hand rule pulls content toward a target that sits on the opposite boundary from the source.
        shape = (6, 1, 1)
        free = np.ones(shape)
        h = np.zeros(shape); h[0, 0, 0] = 1.0
        x = np.zeros((1,) + shape); x[0, -1, 0, 0] = 1.0
        out = torch_rollout(shape, [-6, -6, 0, 0], [0, -6], free, h, x, 60)
        # content must travel 0 -> 5 through the interior, never via the periodic seam
        self.assertGreater(out[-1][1][-1, 0, 0], 0.99)
        x2 = np.zeros_like(x); x2[0, 0, 0, 0] = 1.0  # target at index 0, source at the far end
        h2 = np.zeros(shape); h2[-1, 0, 0] = 1.0
        out2 = torch_rollout(shape, [-6, -6, 0, 0], [0, -6], free, h2, x2, 3)
        self.assertEqual(out2[-1][1][0, 0, 0], 0.0, "content reached index 0 in < 5 steps -> wrapped")

    def test_unmasked_external_gates_are_not_sanitised(self):
        """Robustness probe: IsoRule trusts the caller's gates. A non-zero gate on the boundary slab wraps content."""
        shape = (4, 1, 1)
        free = np.ones(shape)
        h = np.zeros(shape); h[-1, 0, 0] = 1.0
        x = np.zeros((1,) + shape)
        g = np.zeros((3,) + shape); g[0, -1, 0, 0] = 1.0  # boundary face, should be masked
        out = torch_rollout(shape, [0, 0, 0, 0], [0, 0], free, h, x, 1, warm_gates=g)
        self.wrapped = out[0][1][0, 0, 0]
        self.assertGreater(self.wrapped, 0.5)  # documents the latent hazard (only reachable via external gates)

    def test_closed_gates_identity_and_synchrony(self):
        rng = np.random.default_rng(13)
        shape = (4, 4, 4)
        free, h, x = random_case(rng, shape)
        out = torch_rollout(shape, [-6, -6, 0, 0], [0.5, -6], free, h, x, 2)
        np.testing.assert_array_equal(out[0][1], h)  # step 1: zero gates -> content untouched
        self.assertGreater(np.abs(out[0][0]).max(), 0.1)  # ...while gates already moved
        self.assertGreater(np.abs(out[1][1] - h).max(), 1e-3)  # step 2 uses step-1 gates

    def test_kappa_h_zero_makes_rollout_linear_in_content(self):
        rng = np.random.default_rng(14)
        shape = (4, 4, 4)
        free, h, x = random_case(rng, shape, signed=False)
        for kap_h, expect_linear in ((0.0, True), (0.18, False)):
            base = torch_rollout(shape, [-3.5, -3.1, 0.1, 0.04], [kap_h, -1.47], free, h, x, 48)[-1][1]
            for c in (-1.0, 3.0):
                scaled = torch_rollout(shape, [-3.5, -3.1, 0.1, 0.04], [kap_h, -1.47], free, c * h, x, 48)[-1][1]
                linear = np.abs(scaled - c * base).max() < 1e-9
                self.assertEqual(linear, expect_linear, f"kap_h={kap_h} c={c}")

    def test_long_rollout_float32_gpu_stability(self):
        device = "cuda" if CUDA else "cpu"
        rng = np.random.default_rng(15)
        shape = (12, 12, 12)
        free, h, x = random_case(rng, shape, signed=False)
        for a, k in self.params:
            out = torch_rollout(shape, a, k, free, h, x, 1440, device, torch.float32)
            s, m = out[-1]
            self.assertTrue(np.isfinite(m).all() and np.isfinite(s).all())
            self.assertLess(abs(m.sum() - h.sum()) / h.sum(), 1e-5)
            self.assertLessEqual(np.abs(s).max(), 1.0 + 1e-6)  # no noise -> |s| <= 1


class GradientTests(unittest.TestCase):
    def test_gradcheck_float64(self):
        rng = np.random.default_rng(21)
        shape = (3, 3, 2)
        free, h, x = random_case(rng, shape, signed=False)
        t = lambda a: torch.tensor(a, dtype=torch.float64)[None]
        valid, X, H = face_mask(t(free)), t(x), t(h)
        rule = IsoRule(3).double()

        def f(aiso, kap):
            gates, mass = torch.zeros_like(valid), H
            for _ in range(6):
                gates, mass = rule(gates, mass, X, valid, (aiso, kap))
            return mass.square().sum() + gates.square().sum()
        # Keep away from relu kinks: smooth region is generic for random parameters.
        aiso = torch.tensor([-1.3, -0.7, 0.4, 0.2], dtype=torch.float64, requires_grad=True)
        kap = torch.tensor([0.3, -1.1], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(f, (aiso, kap), eps=1e-6, atol=1e-6))

    def test_torch_and_jax_delivery_loss_gradients_agree(self):
        import jax
        import jax.numpy as jnp
        import cin_p2
        data = cin_p2.gen_deliver((4, 4, 4), 8, 4242, T=24)
        with np.load(CK, allow_pickle=False) as ck:
            p = {k: ck[k][0].astype(np.float32) for k in ("aiso", "kap")}
        model = cin_p2.P2Model((4, 4, 4), rule="R1", iso=True)

        def jloss(par):
            def one(X, inj, cm, R, tgt, scale):
                Y, _ = model.rollout(par, X, inj, cm, R, jax.random.PRNGKey(0))
                return ((Y[-1] - tgt) / scale) ** 2
            keys = ("X", "inj", "cm", "R", "tgt", "scale")
            return jnp.mean(jax.vmap(one)(*[jnp.asarray(data[k]) for k in keys]))
        jl, jg = jax.value_and_grad(jloss)({k: jnp.asarray(v) for k, v in p.items()})

        rule = IsoRule(3)
        aiso = torch.tensor(p["aiso"], requires_grad=True)
        kap = torch.tensor(p["kap"], requires_grad=True)
        T = lambda k: torch.as_tensor(data[k])
        goal, mass, valid = T("X"), T("inj")[:, 0], face_mask(T("cm"))
        gates = torch.zeros_like(valid)
        for _ in range(24):
            gates, mass = rule(gates, mass, goal, valid, (aiso, kap))
        err = ((mass * goal[:, 0]).flatten(1).sum(1) - T("tgt")[:, 0]) / T("scale")
        tl = err.square().mean()
        tl.backward()
        self.assertAlmostEqual(float(jl), float(tl), places=5)
        np.testing.assert_allclose(aiso.grad.numpy(), np.asarray(jg["aiso"]), rtol=2e-3, atol=1e-6)
        np.testing.assert_allclose(kap.grad.numpy(), np.asarray(jg["kap"]), rtol=2e-3, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
