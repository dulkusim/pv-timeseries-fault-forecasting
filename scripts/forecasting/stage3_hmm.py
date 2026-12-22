"""Three latent PV states and forward-only inference on contiguous observations."""

import numpy as np
import pandas as pd

STATE_NAMES = ("normal_like", "pre_fault_like", "fault_like")


def segment_lengths(index):
    """Split at every missing minute (including night/unavailable observations)."""
    if len(index) == 0:
        return np.array([], dtype=int)
    if (
        not isinstance(index, pd.DatetimeIndex)
        or not index.is_unique
        or not index.is_monotonic_increasing
    ):
        raise ValueError("Expected a sorted unique minute index")
    breaks = np.flatnonzero((index[1:] - index[:-1]) != pd.Timedelta(minutes=1)) + 1
    return np.diff(np.r_[0, breaks, len(index)])


def causal_filter(values, lengths, start, transition, means, variances):
    """P(z_t | x_1,...,x_t), never a smoothed posterior or a Viterbi path."""
    values = np.asarray(values, dtype=float)
    lengths = np.asarray(lengths, dtype=int)
    if (lengths <= 0).any() or lengths.sum() != len(values):
        raise ValueError("Invalid segment lengths")
    variances = np.maximum(variances, 1e-6)
    delta = values[:, None, :] - means[None, :, :]
    log_emission = -0.5 * (np.log(2 * np.pi * variances) + delta**2 / variances).sum(
        axis=2
    )
    likelihood = np.exp(log_emission - log_emission.max(axis=1, keepdims=True))
    out = np.empty_like(likelihood)
    offset = 0
    for length in lengths:
        prior = start.copy()
        for i in range(offset, offset + length):
            alpha = prior * likelihood[i]
            z = alpha.sum()
            if not np.isfinite(z) or z <= 0:
                raise ValueError("Invalid HMM normalization")
            alpha /= z
            out[i] = alpha
            prior = alpha @ transition
        offset += length
    return out


def fit_hmm(observations, lengths, *, seed=42, max_iter=25):
    """Fit on 2016 only, using a single diagonal Gaussian per latent state."""
    from hmmlearn.hmm import GaussianHMM
    from scipy.optimize import linear_sum_assignment
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(observations)
    x = scaler.transform(observations)
    model = GaussianHMM(
        n_components=3,
        covariance_type="diag",
        n_iter=max_iter,
        tol=1e-3,
        min_covar=1e-3,
        random_state=seed,
        startprob_prior=1.1,
        transmat_prior=1.1,
    )
    model.fit(x, lengths=lengths.tolist())
    cov = np.asarray(model.covars_)
    if cov.ndim == 3:
        cov = np.diagonal(cov, axis1=1, axis2=2)
    start, trans, means = model.startprob_, model.transmat_, model.means_
    if not all(np.isfinite(v).all() for v in (start, trans, means, cov)):
        raise ValueError("HMM fit produced non-finite parameters")
    gamma = causal_filter(x, lengths, start, trans, means, cov)
    # Align arbitrary hidden-state IDs to the three Stage 2 probability columns.
    # This is a training-only association, not proof of physical state semantics.
    association = (gamma.T @ observations[:, 1:4]) / gamma.sum(axis=0)[:, None].clip(
        1e-12
    )
    hidden, semantic = linear_sum_assignment(-association)
    order = hidden[np.argsort(semantic)]
    parameters = {
        "start": start[order].tolist(),
        "transition": trans[np.ix_(order, order)].tolist(),
        "means": means[order].tolist(),
        "variances": cov[order].tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "association": association[order].tolist(),
        "state_names": list(STATE_NAMES),
        "iterations": int(model.monitor_.iter),
        "log_likelihood_history": [float(x) for x in model.monitor_.history],
        "converged_or_iteration_limit": bool(model.monitor_.converged),
    }
    return parameters


def infer(observations, lengths, params):
    x = (observations - np.array(params["scaler_mean"])) / np.array(
        params["scaler_scale"]
    )
    return causal_filter(
        x,
        lengths,
        np.array(params["start"]),
        np.array(params["transition"]),
        np.array(params["means"]),
        np.array(params["variances"]),
    )
