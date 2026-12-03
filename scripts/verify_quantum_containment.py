"""Numerical checks for chapter 16 of docs/Quantum/quantum_math_fa (why the project claims no quantum advantage).

    python scripts/verify_quantum_containment.py [out_json]

Pure numpy state-vector simulation, no quantum library and no project data. It checks:
  T1  the hybrid model's quantum layer (4 qubits, angle encoding R_X once, 2 entangling layers) is, for any weights,
      a linear combination of the 3^4 = 81 classical features prod_i {1, cos a_i, sin a_i}  (theorem 16.2)
  T2  the same for the 8-qubit reservoir (encoding R_Y(a u_i) once, 4 random layers): its 40 features lie in the span
      of 3^8 = 6561 classical features  (corollary 16.4)
  T3  the cost of exact classical simulation (time per forward pass, memory) for n = 2..20  (theorem 16.1)
  T4  the IQP fidelity kernel at the bandwidth the project used (a = 0.1) against its second-order (Fubini-Study)
      expansion  1 - d^T G(z) d  (proposition 16.6)
"""
import itertools
import json
import sys
import time

import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1.0 + 0j, -1.0])
H = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)


def rx(a):
    c, s = np.cos(a / 2), np.sin(a / 2)
    return np.stack([np.stack([c, -1j * s], -1), np.stack([-1j * s, c], -1)], -2)


def ry(a):
    c, s = np.cos(a / 2), np.sin(a / 2)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(complex)


def rz(a):
    e = np.exp(-0.5j * np.asarray(a, float))
    z = np.zeros_like(e)
    return np.stack([np.stack([e, z], -1), np.stack([z, np.conj(e)], -1)], -2)


def rot(phi, theta, omega):            # PennyLane Rot = RZ(omega) RY(theta) RZ(phi)
    return rz(omega) @ ry(theta) @ rz(phi)


def apply1(psi, g, q):
    """psi: (N, 2,...,2); g: (2,2) or (N,2,2); acts on qubit q."""
    psi = np.moveaxis(psi, q + 1, -1)
    if g.ndim == 2:
        psi = psi @ g.T
    else:
        sh = psi.shape
        psi = np.einsum("nij,n...j->n...i", g, psi.reshape(sh[0], -1, 2)).reshape(sh)
    return np.moveaxis(psi, -1, q + 1)


def cnot(psi, c, t):
    psi = psi.copy()
    idx = [slice(None)] * psi.ndim
    idx[c + 1] = 1
    sub = psi[tuple(idx)]
    tt = t if t < c else t - 1
    psi[tuple(idx)] = np.flip(sub, axis=tt + 1)
    return psi


def cz(psi, a, b):
    psi = psi.copy()
    idx = [slice(None)] * psi.ndim
    idx[a + 1] = 1
    idx[b + 1] = 1
    psi[tuple(idx)] *= -1
    return psi


def zz_phase(psi, a, b, phi):          # IsingZZ(phi) = exp(-i phi/2 Z_a Z_b), phi per sample
    n = psi.ndim - 1
    za = np.array([1, -1]).reshape([1] + [2 if k == a else 1 for k in range(n)])
    zb = np.array([1, -1]).reshape([1] + [2 if k == b else 1 for k in range(n)])
    ph = np.exp(-0.5j * phi.reshape([-1] + [1] * n) * za * zb)
    return psi * ph


def zero_state(N, n):
    psi = np.zeros((N,) + (2,) * n, complex)
    psi[(slice(None),) + (0,) * n] = 1
    return psi


def expval(psi, ops):
    """ops: dict qubit -> 2x2 Pauli; returns real <psi|P|psi> per sample."""
    phi = psi
    for q, P in ops.items():
        phi = apply1(phi, P, q)
    N = psi.shape[0]
    return np.real(np.sum(np.conj(psi.reshape(N, -1)) * phi.reshape(N, -1), axis=1))


def trig_features(ang, kind):
    """prod_i {1, c_i, s_i}: 3^n columns. kind 'x' (R_X encoding: cos, -sin) or 'y' (R_Y: cos, sin)."""
    N, n = ang.shape
    base = [np.ones(N), np.cos(ang.T), np.sin(ang.T)]
    cols = []
    for combo in itertools.product(range(3), repeat=n):
        v = np.ones(N)
        for i, c in enumerate(combo):
            if c:
                v = v * base[c][i]
        cols.append(v)
    return np.stack(cols, 1)


def fit_residual(F, y, n_train):
    """least squares on the first n_train rows, max abs error on the held-out rows."""
    coef, *_ = np.linalg.lstsq(F[:n_train], y[:n_train], rcond=None)   # y may hold several columns
    return float(np.max(np.abs(F[n_train:] @ coef - y[n_train:]))), float(np.max(np.abs(y)))


def hybrid_layer(alpha, w, n=4, layers=2):
    N = alpha.shape[0]
    psi = zero_state(N, n)
    for i in range(n):
        psi = apply1(psi, rx(alpha[:, i]), i)
    for l in range(layers):
        for i in range(n):
            psi = apply1(psi, rot(*w[l, i]), i)
        r = (l % (n - 1)) + 1
        for i in range(n):
            psi = cnot(psi, i, (i + r) % n)
    return np.stack([expval(psi, {i: Z}) for i in range(n)], 1)


def reservoir(u, a, theta, n=8, depth=4):
    N = u.shape[0]
    psi = zero_state(N, n)
    for i in range(n):
        psi = apply1(psi, ry(a * u[:, i]), i)
    for d in range(depth):
        for i in range(n):
            psi = apply1(psi, rot(*theta[d, i]), i)
        for i in range(d % 2, n - 1, 2):
            psi = cz(psi, i, i + 1)
    feats = []
    for i in range(n):
        j = (i + 1) % n
        feats += [expval(psi, {i: X}), expval(psi, {i: Y}), expval(psi, {i: Z}),
                  expval(psi, {i: Z, j: Z}), expval(psi, {i: X, j: X})]
    return np.stack(feats, 1)


def iqp_state(z, a, L=2):
    N, n = z.shape
    psi = zero_state(N, n)
    for _ in range(L):
        for i in range(n):
            psi = apply1(psi, H, i)
            psi = apply1(psi, rz(2 * a * z[:, i]), i)
        for i in range(n):
            j = (i + 1) % n
            psi = zz_phase(psi, i, j, 2 * a * a * z[:, i] * z[:, j])
    return psi.reshape(N, -1)


def main():
    rng = np.random.default_rng(0)
    out = {}

    # T1 hybrid layer, 3 random weight draws
    res = []
    for s in range(3):
        w = rng.uniform(-np.pi, np.pi, (2, 4, 3))
        al = rng.uniform(-np.pi, np.pi, (3000, 4))
        m = hybrid_layer(al, w)
        F = trig_features(al, "x")
        res.append(fit_residual(F, m, 2000)[0])
    # a smaller feature set (no products across qubits) must fail, so the check has power
    F1 = np.column_stack([np.ones(len(al)), np.cos(al), np.sin(al)])
    fail = fit_residual(F1, m, 2000)[0]
    out["T1_hybrid_4q"] = {"features": 81, "max_heldout_error": max(res), "error_with_9_separable_features": fail}

    # T2 reservoir, 8 qubits
    th = rng.uniform(-np.pi, np.pi, (4, 8, 3))
    u = rng.uniform(-1, 1, (9000, 8))
    a = 1.5
    phi = reservoir(u, a, th)
    F = trig_features(a * u, "y")
    err = fit_residual(F, phi, 7500)[0]
    out["T2_reservoir_8q"] = {"features_quantum": int(phi.shape[1]), "classical_span": int(F.shape[1]), "max_heldout_error": err}

    # T3 cost of exact simulation (hybrid-style circuit, 2 layers, batch of 64)
    cost = []
    for n in (2, 4, 6, 8, 10, 12, 14, 16, 18):
        w = rng.uniform(-np.pi, np.pi, (2, n, 3))
        B = 64 if n <= 12 else 2
        al = rng.uniform(-np.pi, np.pi, (B, n))
        t0 = time.perf_counter()
        hybrid_layer(al, w, n=n)
        dt = (time.perf_counter() - t0) / B
        cost.append({"qubits": n, "ms_per_sample": dt * 1e3, "state_bytes": 16 * 2 ** n})
    out["T3_cost"] = cost

    # T4 IQP kernel at a = 0.1 vs second-order expansion
    n, a = 8, 0.1
    z = rng.normal(0, 1, (200, n))
    zp = rng.normal(0, 1, (200, n))
    k = np.abs(np.sum(np.conj(iqp_state(z, a)) * iqp_state(zp, a), 1)) ** 2
    eps = 1e-5
    psi0 = iqp_state(z, a)
    d = []
    for i in range(n):
        e = np.zeros(n); e[i] = eps
        d.append((iqp_state(z + e, a) - iqp_state(z - e, a)) / (2 * eps))
    d = np.stack(d, 1)                                    # (N, n, dim)
    inner = np.einsum("nid,njd->nij", np.conj(d), d)
    proj = np.einsum("nid,nd->ni", np.conj(d), psi0)
    G = np.real(inner - np.einsum("ni,nj->nij", proj, np.conj(proj)))
    delta = zp - z
    k2 = 1 - np.einsum("ni,nij,nj->n", delta, G, delta)
    out["T4_kernel_a0.1"] = {"mean_k": float(k.mean()), "min_k": float(k.min()),
                             "max_abs_error_quadratic": float(np.max(np.abs(k - k2))),
                             "mean_abs_error_quadratic": float(np.mean(np.abs(k - k2))),
                             "G_eigen_max_over_a2": float(np.max(np.linalg.eigvalsh(G)) / a ** 2)}

    print(json.dumps(out, indent=1))
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
