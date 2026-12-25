""""
    Svaka ocena preko populacije (dužine N):
    y   prihod (samo se čita gde xi == 1)
    xi  1 ako je jedinica uzorkovana, inače 0
    pi  verovatnoća uključivanja svake jedinice
    i vraća procenu sa donjom i gornjom granicom 90% interval
"""
import numpy as np

from src.robust_optimizer import MinMaxOptimizer_l2
 

Z = 1.645  # 90% dvostranog intrvala normalne raspodele

def sample_mean(y, xi):
    y_lab = y[xi == 1]
    n_lab = len(y_lab)
    est = y_lab.mean()
    se = y_lab.std(ddof=1) / np.sqrt(n_lab)
    return est, est - Z * se, est + Z * se


def ml_assisted(yhat, y, xi, pi):
    N = len(y)

    y_lab = np.where(xi == 1, y, 0.0)
    increments = yhat + (y_lab - yhat) * xi / pi

    est = increments.mean()
    se = increments.std(ddof=1) / np.sqrt(N)
    return est, est - Z * se, est + Z * se

# Klasična ocena sa nejednakim verovatnoćama (bez modela f): Hájek

def design_se(e_lab, pi_lab, N):
    """Ocena standardne greške za (1/N) Σ_s e_i / π_i pri Poason uzorku:
    Var = (1/N²) Σ_U e²(1 - π)/π, ocenjeno sa (1/N²) Σ_s e²(1 - π)/π².
    Populacija je fiksna; slučajan je samo izbor uzorka (dizajn)."""
    return np.sqrt(np.sum(e_lab ** 2 * (1 - pi_lab) / pi_lab ** 2)) / N


def hajek(y, xi, pi):
    """θ̂ = Σ_s (y / π) / Σ_s (1 / π): ponderisani prosek uzorka sa težinama 1/π.
    Varijansa linearizacijom: design_se za (y - θ̂), sa N̂ = Σ_s 1/π.
    Pri uniformnom π ovo je prosek uzorka, sa faktorom (1 - n/N)."""
    lab = xi == 1
    w = 1 / pi[lab]
    N_hat = w.sum()
    est = np.sum(w * y[lab]) / N_hat
    se = design_se(y[lab] - est, pi[lab], N_hat)
    return est, est - Z * se, est + Z * se

# Verovatnoće uključivanja π za tri pravila: uniform, active, robust
#
# Redosled (jednom po n, pre petlje simulacije):
#   2018 (jedinice na kojima f i û NISU trenirani):  τ = choose_tau(...),  c = choose_c(...)
#   2019:  r = choose_r(u_hat, n, c),  pa  pi = make_pi(rule, n, N, u_hat, tau=τ, r=r)
#
# Budžet na 2018 se zadaje kao udeo n / N_2019 (veličina populacije se razlikuje).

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

    opt = MinMaxOptimizer_l2(
        u, pi_active, n, N, c * np.sqrt(N)
    )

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


# Klasično stratifikovano uzorkovanje: proportional i neyman
#
# strata je niz dužine N sa oznakama 0, 1, ..., H-1

def allocate(N_h, n, S_h=None):
    """Broj jedinica n_h po stratumu, sa sum(n_h) = n i 2 <= n_h <= N_h.
    S_h = None: proporcionalno N_h;  inače Nejman: proporcionalno N_h * S_h."""
    N_h = np.asarray(N_h)
    if N_h.min() < 2 or not 2 * len(N_h) <= n <= N_h.sum():
        raise ValueError("nije moguće: svaki stratum mora imati 2 <= n_h <= N_h, uz sum(n_h) = n")

    weights = N_h if S_h is None else N_h * np.asarray(S_h)
    ideal = n * weights / weights.sum()
    n_h = np.clip(np.floor(ideal).astype(int), 2, N_h)

    # zaokruživanje: dodajem (ili oduzimam) po 1 tamo gde je odstupanje od ideal najveće
    while n_h.sum() < n:
        gap = np.where(n_h < N_h, ideal - n_h, -np.inf)
        n_h[np.argmax(gap)] += 1
    while n_h.sum() > n:
        gap = np.where(n_h > 2, n_h - ideal, -np.inf)
        n_h[np.argmax(gap)] -= 1
    return n_h


def stratified_sample(U, strata, n_h):
    """Prost slučajan uzorak bez vraćanja u svakom stratumu: n_h jedinica sa najmanjim U."""
    xi = np.zeros(len(U), dtype=int)
    for h in range(len(n_h)):
        idx = np.flatnonzero(strata == h)
        smallest = np.argpartition(U[idx], n_h[h] - 1)[:n_h[h]]
        xi[idx[smallest]] = 1
    return xi


def stratified_mean(y, xi, strata):
    """θ̂ = Σ_h W_h * ȳ_h, W_h = N_h / N.
    Var = Σ_h W_h² (1 - n_h/N_h) s_h² / n_h, gde je s_h² varijansa uzorka u stratumu."""
    N = len(y)
    est, var = 0.0, 0.0
    for h, N_h in enumerate(np.bincount(strata)):
        y_lab = y[(strata == h) & (xi == 1)]
        n_h = len(y_lab)
        W_h = N_h / N
        est += W_h * y_lab.mean()
        var += W_h ** 2 * (1 - n_h / N_h) * y_lab.var(ddof=1) / n_h
    se = np.sqrt(var)
    return est, est - Z * se, est + Z * se


def make_row(method, model, n, trial, result, xi, theta):
    """Jedan red rezultata simulacije: ocena, 90% interval, pokrivenost, širina, broj označenih."""
    est, lower, upper = result
    return {"method": method, "model": model, "n": n, "trial": trial,
            "estimate": est, "lower": lower, "upper": upper,
            "covered": lower <= theta <= upper, "width": upper - lower,
            "n_lab": int(xi.sum())}
