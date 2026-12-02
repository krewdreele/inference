"""Across-condition rate fits and held-out, free-running nest-selection ODEs."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import block_diag
from scipy.optimize import nnls

from .bees import ACCESS, NOISE, PRIOR, PRIOR_VAR, QUALITY, SITES


STATE = {"x": 0, "z": 1, "m": 2, "u": 3, "D": 4}
MODELS = {"commitment": ("x",), "uncertainty": ("x", "u"), "awareness": ("x", "z"),
          "knowledge": tuple(STATE)}


def features(state, weight, p, model):
    """Each dictionary column multiplies one nonnegative, shared rate."""
    x, z, m, u, disagreement = np.moveaxis(state, -2, 0)
    free = np.maximum(0., 1 - x.sum(axis=-1, keepdims=True))
    exposure = 1 - (1 - p * np.clip(x, 0, 1))**6
    level = weight / (1 + weight)
    tracks_awareness = "z" in MODELS[model]
    pool = free * np.maximum(z - x, 0.) if tracks_awareness else free * np.ones_like(x)
    commit = {}
    for j, site in enumerate(SITES):
        same_site = np.eye(3)[j]
        commit[f"join_low_{site}"] = pool * (1 - level) * same_site
        commit[f"join_high_{site}"] = pool * level * same_site
        commit[f"recruit_{site}"] = pool * exposure * same_site
        commit[f"leave_{site}"] = -x * same_site
    commit["inhibit"] = -x * (x.sum(axis=-1, keepdims=True) - x)
    out = {"x": commit}
    if tracks_awareness:
        out["z"] = {"discover_low": ACCESS * (1 - z) * (1 - level),
                    "discover_high": ACCESS * (1 - z) * level, "transmit": exposure * (1 - z)}
    if "u" in MODELS[model]:
        commit["uncertain_join"] = pool * u
        commit["uncertain_leave"] = -x * u
        out["u"] = {"forget": 1 - u, "private_low": -u**2 * ACCESS * (1 - level),
                    "private_high": -u**2 * ACCESS * level, "social": -u**2 * exposure}
    if model == "knowledge":
        commit["quality_join"] = pool * np.maximum(m - PRIOR, 0.)
        commit["quality_leave"] = -x * np.maximum(PRIOR - m, 0.)
        commit["disagreement_join"] = pool * disagreement
        commit["disagreement_leave"] = -x * disagreement
        gap = QUALITY - m
        out["m"] = {"discovery": ACCESS * (1 - z) * gap, "revisit": z * gap,
                    "report": exposure * gap, "forget": PRIOR - m}
        # New readings and a mixture of informed and uninformed scouts create dispersion.
        surprise = (NOISE + gap**2) / PRIOR_VAR
        out["D"] = {"discovery": ACCESS * (1 - z) * surprise, "report": exposure * (1 - z) * surprise,
                    "sampling": z * u, "convergence": -disagreement}
    return out


def rate_moments(train, cells, model):
    """Accumulate X'X and X'y separately per equation from individual colony paths."""
    blocks = {}
    for path, (_, w, p) in zip(train, cells):
        state = path[:, :-1]
        changes = np.diff(path, axis=1)
        for eq, columns in features(state, w, p, model).items():
            a = np.column_stack([c.ravel() for c in columns.values()])
            y = changes[:, :, STATE[eq]].ravel()
            if eq not in blocks:
                blocks[eq] = [list(columns), np.zeros((a.shape[1], a.shape[1])), np.zeros(a.shape[1])]
            blocks[eq][1] += a.T @ a
            blocks[eq][2] += a.T @ y
    return blocks


def solve_rates(blocks, omit=()):
    rates = {}
    for eq, (names, gram, rhs) in blocks.items():
        active = [i for i, n in enumerate(names) if (eq, n) not in omit]
        values, vectors = np.linalg.eigh(gram[np.ix_(active, active)])
        # Work with a square root of the design Gramian for the constrained solve.
        keep = values > np.finfo(float).eps * len(names) * values.max(initial=0.)
        coeff = np.zeros(len(names))
        if keep.any():
            root = np.sqrt(values[keep])
            matrix = root[:, None] * vectors[:, keep].T
            target = (vectors[:, keep].T @ rhs[active]) / root
            coeff[active] = nnls(matrix, target, maxiter=1000)[0]
        rates[eq] = dict(zip(names, coeff.tolist()))
    return rates


def reduce_rates(blocks, rates):
    """For an affine rate manifold, the MBAM geodesic is a straight line."""
    names, grams, zeros = [], [], []
    for eq, (terms, gram, _) in blocks.items():
        active = [i for i, k in enumerate(terms) if rates[eq][k] > 1e-9]
        zeros.extend((eq, k) for k in terms if rates[eq][k] <= 1e-9)
        if active:
            names.extend((eq, terms[i]) for i in active)
            scales = np.array([rates[eq][terms[i]] for i in active])
            grams.append(gram[np.ix_(active, active)] * np.outer(scales, scales))
    info = {"zero_rates": [".".join(k) for k in zeros]}
    if not names:
        return rates, dict(info, boundary=None, singular_values=[])
    eigenvalues, directions = np.linalg.eigh(block_diag(*grams))
    weakest = directions[:, 0]
    # In relative coordinates each fitted rate starts at one. Either sign of
    # the unit tangent is admissible, so the largest component hits zero first.
    face = names[int(np.argmax(np.abs(weakest)))]
    singular = np.sqrt(np.maximum(0., eigenvalues[::-1]))
    info.update(boundary=".".join(face), singular_values=singular.tolist(),
                rank=int(np.count_nonzero(singular > singular[0] * 1e-7)), positive_rates=len(names))
    return solve_rates(blocks, set(zeros) | {face}), info


def forecast(cells, steps, model, rates):
    weight = np.array([c[1] for c in cells])[:, None]
    p = np.array([c[2] for c in cells])[:, None]
    initial = np.zeros((len(cells), len(STATE), 3))
    initial[:, STATE["m"]] = PRIOR
    initial[:, STATE["u"]] = 1.

    def rhs(t, flat):
        state = flat.reshape(initial.shape)
        delta = np.zeros_like(state)
        for eq, columns in features(state, weight, p, model).items():
            delta[:, STATE[eq]] = sum(rates[eq][k] * col for k, col in columns.items())
        return delta.ravel()

    trajectory = solve_ivp(rhs, (0, steps), initial.ravel(), t_eval=np.arange(1, steps + 1),
                           rtol=2e-5, atol=1e-7)
    if not trajectory.success:
        raise ValueError(trajectory.message)
    return trajectory.y.T.reshape(steps, *initial.shape).swapaxes(0, 1)


def fit_grid(paths, cells, seeds, strengths, probabilities):
    # Hold out combinations in the grid interior and the final quarter of seeds.
    active = [i for i, (policy, _, _) in enumerate(cells) if policy == "active"]
    data = paths[active].astype(float)
    data[..., STATE["u"], :] /= PRIOR_VAR
    data[..., STATE["D"], :] /= PRIOR_VAR
    cells = [cells[i] for i in active]
    held_cells = [i for i, (_, w, p) in enumerate(cells)
                  if w in strengths[1:-1:2] and p in probabilities[1:-1:2]]
    train_cells = [i for i in range(len(cells)) if i not in held_cells]
    split = max(1, 3 * len(seeds) // 4)
    report = dict(training_seeds=seeds[:split], held_out_seeds=seeds[split:],
                  training_cells=[cells[i][1:] for i in train_cells],
                  held_out_cells=[cells[i][1:] for i in held_cells], models={})

    def score(model, rates):
        prediction = forecast(cells, data.shape[2] - 1, model, rates)
        squared = (prediction[:, None] - data[:, split:, 1:])**2
        scores = {}
        for label, indices in (("new_seeds", train_cells), ("new_seeds_and_cells", held_cells)):
            if indices:
                rmse = np.sqrt(squared[indices].mean(axis=(0, 1, 2, 4)))
                scores[label] = {eq: float(rmse[STATE[eq]] * (PRIOR_VAR if eq in ("u", "D") else 1.))
                                 for eq in MODELS[model]}
        return {"rates": rates, "rmse": scores}

    for model in MODELS:
        blocks = rate_moments(data[train_cells, :split], [cells[i] for i in train_cells], model)
        rates = solve_rates(blocks)
        report["models"][model] = score(model, rates)
        if model == "knowledge":
            reduced, face = reduce_rates(blocks, rates)
            report["reduction"] = {**face, **score(model, reduced)}
    return report
