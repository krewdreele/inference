"""Fit commitment and uncertainty rates, then score freely integrated trajectories."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar, nnls

from .bees import PRIOR_VAR, SITES


NAMES = [f"{term}_{s}" for term in ("discovery", "recruitment", "abandonment") for s in SITES]
NAMES += ["inhibition", "investigation_commitment", "uncertainty_input", "learning"]


def design(x, u, response):
    """Linear rate coefficients at a specified investigation response; u is in prior units."""
    free = 1 - x.sum(axis=1, keepdims=True)
    eye = np.eye(3)
    matrix = np.zeros((len(x), 6, len(NAMES)))
    matrix[:, :3, :3] = free[:, :, None] * eye
    matrix[:, :3, 3:6] = (free * x)[:, :, None] * eye
    matrix[:, :3, 6:9] = -x[:, :, None] * eye
    matrix[:, :3, 9] = -x * (x.sum(axis=1, keepdims=True) - x)
    matrix[:, :3, 10] = free * response
    matrix[:, 3:, 11] = 1.
    matrix[:, 3:, 12] = -response * u**2
    return matrix.reshape(-1, len(NAMES))


def response_curve(u, model, log_k):
    if model == "linear":
        return u
    if model == "saturated":
        return np.ones_like(u)
    return u / (np.exp(log_k) + u)


def boundary_step(matrix_at, rates, log_k):
    """Trace the weakest local geodesic to a zero-rate face or a saturation limit."""
    matrix = matrix_at(log_k)
    active = np.flatnonzero(rates > 1e-9)
    scales = rates[active]
    h = 1e-3

    def geometry(position):
        k = position[-1]
        center, left, right = (matrix_at(k + delta)[:, active] * scales for delta in (0, -h, h))
        derivative = (right - left) / (2 * h)
        jac = np.column_stack((center, derivative @ position[:-1]))
        return jac, derivative, (right - 2 * center + left) / h**2

    start = np.r_[np.ones(len(active)), log_k]
    jac, _, _ = geometry(start)
    _, singular, directions = np.linalg.svd(jac, full_matrices=False)
    direction = directions[-1]
    info = {"already_zero": [NAMES[i] for i in np.flatnonzero(rates <= 1e-9)],
            "singular_values": singular.tolist()}

    def motion(time, state):
        p, v = np.split(state, 2)
        jac, first, second = geometry(p)
        curvature = 2 * v[-1] * (first @ v[:-1]) + v[-1]**2 * (second @ p[:-1])
        acceleration = np.linalg.lstsq(jac, -curvature, rcond=1e-9)[0]
        return np.r_[v, acceleration]

    def boundary(time, state):
        p = state[:len(start)]
        return min(p[:-1].min(), 8 - abs(p[-1]))

    boundary.terminal = True
    hits = []
    for sign in (1, -1):
        path = solve_ivp(motion, (0, 4), np.r_[start, sign * direction], events=boundary,
                         rtol=2e-4, atol=1e-6, max_step=.4)
        if len(path.t_events[0]):
            p = path.y_events[0][0][:len(start)]
            face = ("linear" if p[-1] > 0 else "saturated") if abs(p[-1]) > 7.99 else NAMES[active[p[:-1].argmin()]]
            hits.append((float(path.t_events[0][0]), face))
    info["boundary"] = min(hits)[1] if hits else None
    return info


def fit_phase(training, held_out):
    """Each trajectory has three commitment fractions and three normalized variances."""
    train = np.mean(training, axis=0)
    x, u = np.split(train[:-1], 2, axis=1)
    target = np.diff(train, axis=0).ravel()

    def fit(model, omit=()):
        keep = np.arange(10 if model == "conventional" else len(NAMES))
        if model == "saturated":
            # A constant investigation flux is indistinguishable from discovery.
            omit = set(omit) | {"investigation_commitment"}
        keep = np.array([i for i in keep if NAMES[i] not in omit])

        def matrix(k):
            return design(x, u, response_curve(u, model, k))

        def solve(k):
            m = matrix(k)[:, keep]
            # The conventional model predicts commitment only.
            y = target
            if model == "conventional":
                m = m.reshape(len(x), 6, -1)[:, :3].reshape(-1, len(keep))
                y = target.reshape(-1, 6)[:, :3].ravel()
            coef, residual = nnls(m, y, maxiter=1000)
            return coef, residual

        k = 0.
        if model == "extended":
            k = minimize_scalar(lambda v: solve(v)[1], bounds=(-8., 8.), method="bounded").x
        rates = np.zeros(len(NAMES))
        rates[keep], residual = solve(k)
        report = {"rates": {NAMES[i]: float(rates[i]) for i in keep}, "training_rate_l2": float(residual)}
        if model == "extended":
            report["half_saturation_prior_units"] = float(np.exp(k))

        def rhs(time, state):
            xc, uc = np.split(state[None, :], 2, axis=1)
            return design(xc, uc, response_curve(uc, model, k)) @ rates

        errors = []
        for observed in held_out:
            pred = solve_ivp(rhs, (0, len(observed) - 1), observed[0], t_eval=np.arange(1, len(observed)),
                             rtol=1e-5, atol=1e-7)
            if not pred.success:
                raise ValueError(pred.message)
            errors.append((pred.y.T - observed[1:])**2)
        if errors:
            rmse = np.sqrt(np.mean(errors, axis=(0, 1)))
            report["held_out_commitment_rmse"] = float(np.sqrt(np.mean(rmse[:3]**2)))
            if model != "conventional":
                report["held_out_variance_rmse"] = float(PRIOR_VAR * np.sqrt(np.mean(rmse[3:]**2)))
        return report, rates, k

    conventional, _, _ = fit("conventional")
    extended, rates, k = fit("extended")
    if abs(k) >= 7.99:
        reduction = {"boundary": "linear" if k > 0 else "saturated",
                     "method": "half-saturation reached profile endpoint"}
    else:
        reduction = boundary_step(lambda v: design(x, u, response_curve(u, "extended", v)), rates, k)
        reduction["method"] = "weakest geodesic on positive fitted rates and log half-saturation"
    boundary = reduction["boundary"]
    omit = set(reduction.get("already_zero", []))
    if boundary in ("linear", "saturated"):
        if boundary == "saturated" and rates[10] > 0:
            omit.difference_update(NAMES[:3])
        reduction["refit"] = fit(boundary, omit)[0]
    elif boundary is not None:
        reduction["refit"] = fit("extended", omit | {boundary})[0]
    return {"conventional": conventional, "extended": extended, "reduction": reduction}
