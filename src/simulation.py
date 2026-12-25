"""Simulacija uzorkovanja, zajednička za 03_simulation.ipynb i 04_transfer_indiana.ipynb.

Redosled:
    calibration = load_calibration()                      # Kalifornija 2018, deo 'cal'
    y, models, strata = load_population("CA", calibration)   # populacija 2019
    results, params = run(y, models, strata, calibration["S_h"], n_values, n_trials)
    summary = summarize(results, y.mean())
"""
import time

import numpy as np
import pandas as pd

from src.data import load_year, TARGET
from src.estimators import (Z, sample_mean, ml_assisted, make_pi, choose_tau,
                            allocate, stratified_sample, stratified_mean)
from src.models import MODELS_DIR, MODEL_NAMES, SEED, predict

RULES = ["uniform", "active"]   # pravila za π
N_STRATA = 10

# redosled metoda u tabelama; uniform_linear = linearni model + uniformni uzorak
METHODS = ["sample_mean", "uniform_linear", "uniform", "active", "neyman"]
# ista boja za istu metodu na svim graficima
COLORS = {"sample_mean": "gray", "uniform_linear": "C1", "uniform": "C2", "active": "C3",
          "neyman": "black"}


def load_calibration():
    """Sve što se podešava pre uzorkovanja, samo iz dela 'cal' za Kaliforniju 2018."""
    split = dict(np.load(MODELS_DIR / "split_2018.npz"))
    cal_df = load_year(2018).iloc[split["cal"]]
    y_cal = cal_df[TARGET].to_numpy()

    calibration = {"u_cal": {}, "e_cal": {}}
    for name in MODEL_NAMES:
        calibration["u_cal"][name] = predict(f"u_hat_{name}", cal_df)   # û(X)
        calibration["e_cal"][name] = y_cal - predict(name, cal_df)      # prave greške Y - f(X)

    # granice stratuma: decili linearnih predviđanja
    pred_cal = predict("linear", cal_df)
    edges = np.quantile(pred_cal, np.linspace(0, 1, N_STRATA + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    strata_cal = np.digitize(pred_cal, edges) - 1   # oznake 0, ..., H-1

    # S_h: standardna devijacija pravog prihoda u stratumu
    calibration["edges"] = edges
    calibration["S_h"] = np.array([y_cal[strata_cal == h].std(ddof=1) for h in range(N_STRATA)])
    return calibration


def load_population(state, calibration):
    """Populacija 2019 za jednu državu: prihodi y, ulazi za svaki model i oznake stratuma."""
    pop = load_year(2019, state=state)

    models = {}
    for name in MODEL_NAMES:
        models[name] = {
            "yhat": predict(name, pop),               # f(X)
            "u_hat": predict(f"u_hat_{name}", pop),   # û(X)
            "u_cal": calibration["u_cal"][name],
            "e_cal": calibration["e_cal"][name],
        }

    strata = np.digitize(models["linear"]["yhat"], calibration["edges"]) - 1
    return pop[TARGET].to_numpy(), models, strata


def model_quality(y, models):
    """Kvalitet predviđanja svakog modela na populaciji."""
    rows = []
    for name, m in models.items():
        e = y - m["yhat"]
        rows.append({"model": name,
                     "R2": 1 - np.mean(e ** 2) / y.var(),
                     "R2_centered": 1 - e.var() / y.var(),   # R² kada se oduzme prosečna greška
                     "mean_residual": e.mean(),
                     "corr_u_abs_e": np.corrcoef(m["u_hat"], np.abs(e))[0, 1]})
    return pd.DataFrame(rows).set_index("model")


def choose_pis(models, N, n):
    """π za oba pravila i svaki model; τ se bira jednom po (model, n)."""
    pis, params = {}, []
    for name, m in models.items():
        # budžet na 'cal' je isti udeo populacije kao n / N
        tau = choose_tau(m["u_cal"], m["e_cal"], n / N)
        pis[name] = {
            "uniform": make_pi("uniform", n, N),
            "active": make_pi("active", n, N, m["u_hat"], tau=tau),
        }
        params.append({"model": name, "n": n, "tau": tau})
        print(f"  {name}: tau = {tau:.2f}")
    return pis, params


def make_row(method, model, n, trial, result, xi, theta):
    """Jedan red rezultata simulacije: ocena, 90% interval, pokrivenost, širina, broj označenih."""
    est, lower, upper = result
    return {"method": method, "model": model, "n": n, "trial": trial,
            "estimate": est, "lower": lower, "upper": upper,
            "covered": lower <= theta <= upper, "width": upper - lower,
            "n_lab": int(xi.sum())}


def run(y, models, strata, S_h, n_values, n_trials):
    """Cela simulacija: za svako n jednom bira π, a zatim n_trials puta izvlači uzorak."""
    N = len(y)
    N_h = np.bincount(strata, minlength=len(S_h))
    theta = y.mean()   # prava srednja vrednost populacije, θ*
    rows, params = [], []

    for n in n_values:
        print(f"\nn = {n}")
        start = time.time()
        pi_unif = make_pi("uniform", n, N)
        pis, p = choose_pis(models, N, n)
        params += p
        n_h = allocate(N_h, n, S_h)
        print(f"  neyman: n_h = {n_h}")

        for trial in range(n_trials):
            # isto U za sve metode, pa razlike među njima ne potiču od različite sreće pri izboru
            U = np.random.default_rng([SEED, n, trial]).random(N)

            # prosek uzorka: uniformni uzorak, ne zavisi od modela
            xi = (U < pi_unif).astype(int)
            rows.append(make_row("sample_mean", "none", n, trial, sample_mean(y, xi), xi, theta))

            # neyman: u svakom stratumu n_h jedinica sa najmanjim U
            xi = stratified_sample(U, strata, n_h)
            rows.append(make_row("neyman", "none", n, trial, stratified_mean(y, xi, strata), xi, theta))

            # ML-assisted: jedna ocena, dva pravila za π, svaki model sa svojim û
            for name, m in models.items():
                for rule in RULES:
                    pi = pis[name][rule]
                    xi = (U < pi).astype(int)
                    rows.append(make_row(rule, name, n, trial, ml_assisted(m["yhat"], y, xi, pi), xi, theta))

        print(f"  {n_trials} ponavljanja: {time.time() - start:.0f} s")

    return pd.DataFrame(rows), pd.DataFrame(params)


def summarize(results, theta):
    """Proseci po (metoda, model, n).

    se_ratio = prosečna standardna greška iz intervala / stvarno rasipanje ocena;
    vrednost blizu 1 znači da standardna greška dobro meri neizvesnost."""
    results = results.assign(error=results["estimate"] - theta,
                             se=results["width"] / (2 * Z))
    summary = results.groupby(["method", "model", "n"]).agg(
        bias=("error", "mean"),
        width=("width", "mean"),
        coverage=("covered", "mean"),
        n_lab=("n_lab", "mean"),
        mean_se=("se", "mean"),
        sd_estimate=("estimate", "std"),
    ).reset_index()
    summary["se_ratio"] = summary["mean_se"] / summary["sd_estimate"]
    return summary.drop(columns=["mean_se", "sd_estimate"])


def table_for_model(summary, model, value):
    """Tabela n x metoda za jedan model, zajedno sa metodama koje ne zavise od modela."""
    linear = summary[(summary["method"] == "uniform") & (summary["model"] == "linear")]
    linear = linear.assign(method="uniform_linear")
    show = pd.concat([summary[summary["model"].isin(["none", model])], linear])
    return show.pivot(index="n", columns="method", values=value)[METHODS]
