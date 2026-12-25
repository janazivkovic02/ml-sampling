"""Ocene proseka populacije i pravila uzorkovanja.

Ulazi svake ocene (nizovi dužine N, po jedna vrednost za svaku osobu u populaciji):
    y     prihod (čita se samo gde je xi == 1)
    xi    1 ako je osoba u uzorku, inače 0
    pi    verovatnoća uključivanja osobe u uzorak
    yhat  predviđanje f(X)
Svaka ocena vraća (ocena, donja granica, gornja granica) 90% intervala.

Populacija je konačna i cilj je njen prosek, pa sve standardne greške mere samo slučajnost
izbora uzorka. Kada bi cela populacija bila u uzorku, standardna greška bi bila 0.
"""
import numpy as np


Z = 1.645  # kvantil normalne raspodele za dvostrani 90% interval


def sample_mean(y, xi):
    """Prosek uniformnog uzorka. Var = (1 - n_lab/N) * s² / n_lab."""
    N = len(y)
    y_lab = y[xi == 1]
    n_lab = len(y_lab)

    est = y_lab.mean()
    se = np.sqrt((1 - n_lab / N) * y_lab.var(ddof=1) / n_lab)
    return est, est - Z * se, est + Z * se


def ml_assisted(yhat, y, xi, pi):
    """θ̂ = (1/N) Σ [f(X) + (Y - f(X)) * xi / pi].
    Var = (1/N²) Σ_uzorak (Y - f(X))² (1 - pi) / pi².

    Važi kada se svaka osoba bira nezavisno od ostalih, sa verovatnoćom pi."""
    N = len(y)
    error = np.where(xi == 1, y - yhat, 0.0)   # greška modela, poznata samo u uzorku

    est = np.mean(yhat + error / pi)
    se = np.sqrt(np.sum(error ** 2 * (1 - pi) / pi ** 2)) / N
    return est, est - Z * se, est + Z * se


# Verovatnoće uključivanja π za dva pravila: uniform, active
#
# Redosled (jednom po n, pre petlje simulacije):
#   2018 (jedinice na kojima f i û NISU trenirani):  τ = choose_tau(...)
#   2019:  pi = make_pi(rule, n, N, u_hat, tau=τ)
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


def make_pi(rule, n, N, u_hat=None, tau=None):
    if rule == "uniform":
        return np.full(N, n / N)

    if u_hat is None or len(u_hat) != N:
        raise ValueError(f"{rule}: potreban je u_hat dužine N")
    u = _prep_u(u_hat)
    if rule == "active":
        if tau is None:
            raise ValueError("active: potreban je tau")
        return _cap_and_scale((1 - tau) * u + tau, n)
    raise ValueError(f"nepoznato pravilo: {rule}")


def design_variance(e, pi):
    e = np.asarray(e, dtype=float)
    return np.sum(e ** 2 * (1 - pi) / pi)


def choose_tau(u_cal, e_cal, frac, taus=np.linspace(0, 1, 21)):
    n_cal = frac * len(u_cal)
    scores = [design_variance(e_cal, make_pi("active", n_cal, len(u_cal), u_cal, tau=t)) for t in taus]
    return taus[int(np.argmin(scores))]


# Klasično stratifikovano uzorkovanje: neyman
#
# strata je niz dužine N sa oznakama 0, 1, ..., H-1

def allocate(N_h, n, S_h):
    """Broj jedinica n_h po stratumu, sa sum(n_h) = n i 2 <= n_h <= N_h.
    Nejmanova alokacija: n_h je proporcionalno N_h * S_h."""
    N_h = np.asarray(N_h)
    if N_h.min() < 2 or not 2 * len(N_h) <= n <= N_h.sum():
        raise ValueError("nije moguće: svaki stratum mora imati 2 <= n_h <= N_h, uz sum(n_h) = n")

    weights = N_h * np.asarray(S_h)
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
