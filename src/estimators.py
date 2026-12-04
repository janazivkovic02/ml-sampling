""""
    Svaka ocena uzima obične nizove preko cele populacije (dužine N):
    y   prihod (samo se čita gde xi == 1)
    xi  1 ako je jedinica uzorkovana, inače 0
    pi  verovatnoća uključivanja svake jedinice
    i vraća procenu sa donjom i gornjom granicom 90% interval
"""
from sklearn.linear_model import LinearRegression
from sklearn import ensemble
from sklearn import model_selection
from sklearn import preprocessing

import numpy as np
import pandas as pd
import xgboost
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from robust_optimizer import MinMaxOptimizer_l2
 

Z = 1.645  # 90% dvostranog intrvala normalne raspodele

NUMERIC = ["AGEP", "WKHP", "SCHL"]
LOW_CARD = ["COW", "MAR", "SEX", "RAC1P"] 

def design_matrix(df):
    dummies = pd.get_dummies(df[LOW_CARD].astype(str), drop_first=True)
    X = pd.concat([df[NUMERIC], dummies], axis=1).astype(float)
    X.insert(0, "intercept", 1.0)
    return X.to_numpy()


def sample_mean(y, xi):
    y_lab = y[xi == 1]
    n_lab = len(y_lab)
    est = y_lab.mean()
    se = y_lab.std(ddof=1) / np.sqrt(n_lab)
    return est, est - Z * se, est + Z * se


def greg(X, y, xi, pi):
    lab = xi == 1
    N = len(y)
    n_lab = lab.sum()

    # linearna regresija na uzorku, predviđanje za celu populaciju
    model = LinearRegression().fit(X[lab], y[lab])
    fit = model.predict(X)
    resid = y[lab] - fit[lab]

    # prosek predviđanja preko svih + ponderisani prosek reziduala iz uzorka
    est = fit.mean() + (resid / pi[lab]).sum() / N

    se = resid.std(ddof=X.shape[1]) / np.sqrt(n_lab)
    return est, est - Z * se, est + Z * se

def ml_assisted(yhat, y, xi, pi):
    N = len(y)

    y_lab = np.where(xi == 1, y, 0.0)
    increments = yhat + (y_lab - yhat) * xi / pi

    est = increments.mean()
    se = increments.std(ddof=1) / np.sqrt(N)
    return est, est - Z * se, est + Z * se


# ---------------------------------------------------------------------------
# Verovatnoće uključivanja π za tri pravila: uniform, active, robust
#
# Redosled (jednom po n, pre petlje simulacije):
#   2018 (jedinice na kojima f i û NISU trenirani):  τ = choose_tau(...),  c = choose_c(...)
#   2019:  r = choose_r(u_hat, n, c),  pa  pi = make_pi(rule, n, N, u_hat, tau=τ, r=r)
#
# Budžet na 2018 se zadaje kao udeo n / N_2019 (veličina populacije se razlikuje).
# ---------------------------------------------------------------------------

def _cap_and_scale(w, n):
    w = np.asarray(w, dtype=float)
    N = len(w)
    if not 0 < n <= N:
        raise ValueError(f"n mora biti u (0, N]; n = {n}, N = {N}")
    if np.any(w <= 0):
        raise ValueError("sve težine w moraju biti > 0 (inače π = 0 i ocena je pristrasna)")

    pi = np.empty(N)
    capped = np.zeros(N, dtype=bool)
    while True:
        free = ~capped
        pi[capped] = 1.0
        pi[free] = w[free] * (n - capped.sum()) / w[free].sum()
        over = free & (pi > 1)
        if not over.any():
            return pi
        capped |= over


def _prep_u(u_hat, u_floor=0.01):
    u = np.asarray(u_hat, dtype=float)
    u = u / np.mean(np.clip(u, 0, None))
    return np.maximum(u, u_floor)


def make_pi(rule, n, N, u_hat=None, tau=None, r=None):
    if rule == "uniform":
        return np.full(N, n / N)

    if u_hat is None or len(u_hat) != N:
        raise ValueError(f"{rule}: potreban je u_hat dužine N")
    u = _prep_u(u_hat)
    if rule == "active":
        if tau is None:
            raise ValueError("active: potreban je tau")
        return _cap_and_scale((1 - tau) * u + tau, n)
    if rule == "robust":
        if r is None:
            raise ValueError("robust: potreban je r")
        return _cap_and_scale(u ** (1 - r), n)
    raise ValueError(f"nepoznato pravilo: {rule}")


def design_variance(e, pi):
    e = np.asarray(e, dtype=float)
    return np.sum(e ** 2 * (1 - pi) / pi)


def choose_r(u_hat, n, c):
    u = _prep_u(u_hat)
    N = len(u)
    pi_active = _cap_and_scale(u, n)         
    opt = MinMaxOptimizer_l2(u, pi_active, n, N, c * np.sqrt(N))
    _, r = opt.optimize()
    return r


def choose_tau(u_cal, e_cal, frac, taus=np.linspace(0, 1, 21)):
    n_cal = frac * len(u_cal)
    scores = [design_variance(e_cal, make_pi("active", n_cal, len(u_cal), u_cal, tau=t)) for t in taus]
    return taus[int(np.argmin(scores))]


def choose_c(u_cal, e_cal, frac, c_grid=None, k=5, seed=0):
    if c_grid is None:
        c_grid = np.concatenate([[0.0], np.geomspace(0.01, 100, 21)])
    u_cal = np.asarray(u_cal, dtype=float)
    e_cal = np.asarray(e_cal, dtype=float)
    folds = np.array_split(np.random.default_rng(seed).permutation(len(u_cal)), k)

    scores = np.zeros(len(c_grid))
    for j, c in enumerate(c_grid):
        for idx in folds:
            n_f = frac * len(idx)
            r = choose_r(u_cal[idx], n_f, c)
            pi = make_pi("robust", n_f, len(idx), u_cal[idx], r=r)
            scores[j] += design_variance(e_cal[idx], pi)
    return c_grid[int(np.argmin(scores))], scores