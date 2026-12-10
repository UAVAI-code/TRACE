"""Component calibration and finite-grid probability compatibility."""
import itertools
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

TOLERANCES = np.array([.01, .02, .05])
DIFFERENCE = np.array([[-1., 0, 0], [1, -1, 0], [0, 1, -1], [0, 0, 1]])
CONSTANT = np.array([1., 0, 0, 0])
SUBSETS = np.array([[bool((k >> j) & 1) for j in range(4)] for k in range(1, 15)])
PROBABILITY_CUTS = SUBSETS.astype(float) @ DIFFERENCE
OFFSETS = SUBSETS.astype(float) @ CONSTANT
MONOTONE = np.array([[-1., 1., 0.], [0., -1., 1.]])


def map_probability(p, mapping):
    if mapping['slope'] < 0:
        raise ValueError('Calibration slope must be nonnegative.')
    return expit(mapping['slope']*logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1-1e-6))+mapping['intercept'])


def scale_matrix(seed, rows, columns, exact=False):
    """Scale positive cells to prescribed component marginals."""
    F = np.maximum(np.asarray(seed, dtype=float), 1e-12).copy()
    active = np.arange(len(F))
    for step in range(10000 if exact else 300):
        F[active] *= (rows[active]/np.maximum(F[active].sum(axis=2), 1e-25))[:, :, None]
        F[active] *= (columns[active]/np.maximum(F[active].sum(axis=1), 1e-25))[:, None, :]
        if exact and step % 20 == 19:
            error = np.maximum(abs(F[active].sum(axis=2)-rows[active]).max(axis=1),
                               abs(F[active].sum(axis=1)-columns[active]).max(axis=1))
            active = active[error > 1e-10]
            if not len(active):
                break
    tolerance = 1e-7 if exact else 1e-5
    if (np.max(abs(F.sum(axis=2)-rows)) > tolerance or
            np.max(abs(F.sum(axis=1)-columns)) > tolerance):
        raise RuntimeError('Component matrix scaling failed to converge.')
    return F


def calibrate_table(J, positive_edges, cap, maps, exact=False):
    edges = np.asarray(positive_edges)
    lower = np.minimum(edges[:-1], cap)
    upper = np.minimum(edges[1:], cap)
    survival = np.c_[np.zeros(3), np.clip((upper[None, :]-TOLERANCES[:, None])/np.maximum(upper-lower, 1e-8), 0, 1)]
    binning = np.vstack([1-survival[0], -np.diff(survival, axis=0), survival[-1]])
    su = map_probability(J.sum(axis=2) @ survival.T, maps['estimation'])
    sv = map_probability(J.sum(axis=1) @ survival.T, maps['spatial'])
    u = np.c_[1-su[:, :1], -np.diff(su, axis=1), su[:, -1:]]
    v = np.c_[1-sv[:, :1], -np.diff(sv, axis=1), sv[:, -1:]]
    coarse = np.einsum('ki,bij,lj->bkl', binning, J, binning)
    return scale_matrix(coarse, u, v, exact=exact)


def triangle_cuts(cap):
    """Network-flow cut inequalities for |u-v| <= y <= u+v in four bins."""
    lower = np.r_[0, TOLERANCES]
    upper = np.r_[TOLERANCES, cap]
    allowed = np.zeros((4, 4, 4), dtype=bool)
    for y, u, v in itertools.product(range(4), repeat=3):
        indices = np.array([y, u, v])
        lo, hi = lower[indices], upper[indices]
        allowed[y, u, v] = all(lo[i] < sum(hi[j] for j in range(3) if j != i)-1e-12 for i in range(3))
    return np.array([np.any(allowed[s], axis=0).ravel() for s in SUBSETS], dtype=float)


def max_violation(F, total_risk, cap):
    h = F.reshape(-1, 16) @ triangle_cuts(cap).T-OFFSETS
    return np.maximum(np.asarray(total_risk) @ PROBABILITY_CUTS.T-h, 0).max(axis=1)


def compatible_total(F, total_risk, cap):
    """Keep the component table fixed, project three total risks when needed.

    Compatibility is defined on the reported finite tolerance partition.
    This does not assert a fully specified continuous three-error distribution.
    """
    p = np.asarray(total_risk, dtype=float).copy()
    h = F.reshape(-1, 16) @ triangle_cuts(cap).T-OFFSETS
    needs = np.flatnonzero(max_violation(F, p, cap) > 1e-10)
    A = np.vstack([PROBABILITY_CUTS, MONOTONE])
    for i in needs:
        bounds = np.r_[h[i], 0., 0.]
        initial = p[i].copy()
        result = minimize(lambda z: .5*np.sum((z-initial)**2), initial,
                          jac=lambda z: z-initial, bounds=[(0., 1.)]*3,
                          constraints=[{'type': 'ineq', 'fun': lambda z: bounds-A @ z,
                                        'jac': lambda z: -A}],
                          method='SLSQP', options={'ftol': 1e-13, 'maxiter': 200})
        if not result.success or np.max(A @ result.x-bounds) > 1e-8:
            raise RuntimeError('Finite-grid compatibility projection failed: '+result.message)
        p[i] = result.x
    if np.max(max_violation(F, p, cap), initial=0) > 1e-8:
        raise RuntimeError('Probability compatibility check failed.')
    return p, len(needs)
