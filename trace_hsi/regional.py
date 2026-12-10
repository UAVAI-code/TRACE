"""Combine regional probability tables before averaging ensemble queries."""
import numpy as np

TOLERANCES = (.01, .02, .05)


def _split(tolerance):
    try:
        return TOLERANCES.index(float(tolerance)) + 1
    except (TypeError, ValueError) as exc:
        raise ValueError('Component tolerances must be one of 0.01, 0.02 and 0.05.') from exc


def area_weights(values, shape):
    """Return nonnegative weights of shape (N,R), each row summing to one."""
    try:
        weights = np.broadcast_to(np.asarray(values, dtype=float), shape)
    except ValueError as exc:
        raise ValueError('Area weights must have shape (R,) or (N,R).') from exc
    if (not np.isfinite(weights).all() or (weights < 0).any()
            or not np.allclose(weights.sum(axis=1), 1, atol=1e-8, rtol=0)):
        raise ValueError('Area weights must be finite, nonnegative and sum to one per input.')
    return weights


def aggregate_regional_tables(member_tables, weights, *,
                              estimation_tolerance=.02, spatial_tolerance=.02):
    """Query calibrated tables of shape (members,N,regions,4,4).

    For each member, area-average its regional tables and compute the product
    of its two pooled marginals. Average member outputs only after those
    operations. Both controls therefore retain the same aggregate marginals.
    The reported joint risks are expected area fractions.
    """
    tables = np.asarray(member_tables, dtype=float)
    if (tables.ndim != 5 or tables.shape[-2:] != (4, 4)
            or any(size == 0 for size in tables.shape[:3])):
        raise ValueError('Expected member tables with shape (M,N,R,4,4), with M,N,R positive.')
    if (not np.isfinite(tables).all() or (tables < 0).any()
            or not np.allclose(tables.sum(axis=(-2, -1)), 1, atol=1e-6, rtol=0)):
        raise ValueError('Regional tables must contain finite, nonnegative unit probability masses.')
    u, v = _split(estimation_tolerance), _split(spatial_tolerance)
    w = area_weights(weights, tables.shape[1:3])
    members = np.sum(w[None, :, :, None, None] * tables, axis=2)
    # Multiplication is nonlinear and must precede ensemble averaging.
    independent = members.sum(axis=-1)[..., :, None] * members.sum(axis=-2)[..., None, :]
    aggregate = members.mean(axis=0)
    pooled = independent.mean(axis=0)
    return {
        'local_tables': tables.mean(axis=0),
        'aggregate_table': aggregate,
        'pooled_product_table': pooled,
        'joint_failure_area': aggregate[:, u:, v:].sum(axis=(1, 2)),
        'joint_qualified_area': aggregate[:, :u, :v].sum(axis=(1, 2)),
        'pooled_product_joint_failure_area': pooled[:, u:, v:].sum(axis=(1, 2)),
        'regional_budgets': [float(estimation_tolerance), float(spatial_tolerance)],
    }
