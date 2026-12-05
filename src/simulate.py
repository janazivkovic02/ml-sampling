"""Simulacija: ponavljanja za svaku kombinaciju (ocena, model, n).

Populacija je ACS CA 2019: X je poznato za sve, Y se "vidi" samo za uzorkovane.
Sve sporo se radi jednom, pre petlje:
    - predviđanja f i û za 2019 su već u data/predictions_2019.parquet (python -m src.models)
    - τ i c se biraju na delu 'cal' iz 2018, r na 2019 (jednom po modelu i n)
U svakom ponavljanju se samo ponovo izvlači ξ_i ~ Bernoulli(π_i).

Svi metodi dele iste slučajne brojeve: za svako (n, trial) izvlači se jedan vektor
U ~ Uniform(0, 1) dužine N, i ξ_i = 1 gde je U_i < π_i. Tako se pravila razlikuju
samo po π, a ne po sreći u izvlačenju (sample mean, GREG i uniform imaju isti uzorak).

"""
import sys
import time

import numpy as np
import pandas as pd

from src.data import DATA_DIR, load_year, TARGET
from src.estimators import (design_matrix, sample_mean, greg, ml_assisted,
                            make_pi, choose_tau, choose_c, choose_r)
from src.models import MODELS_DIR, RESULTS_DIR, MODEL_NAMES, SEED, predict


N_VALUES = [250, 500, 1000, 2000, 5000]
N_TRIALS = 1000
RULES = ["uniform", "active", "robust"]


def load_inputs():
    pop = load_year(2019)
    predictions = pd.read_parquet(DATA_DIR / "predictions_2019.parquet")
    if len(predictions) != len(pop):
        raise ValueError("predictions_2019.parquet ne odgovara load_year(2019); pokrenuti python -m src.models")

    # deo 'cal' iz 2018: ni f ni û nisu videli ove redove
    df2018 = load_year(2018)
    split = dict(np.load(MODELS_DIR / "split_2018.npz"))
    cal_df = df2018.iloc[split["cal"]]
    y_cal = cal_df[TARGET].to_numpy()

    models = {}
    for name in MODEL_NAMES:
        models[name] = {
            "yhat": predictions[name].to_numpy(),               # f(X) za 2019
            "u_hat": predictions[f"u_hat_{name}"].to_numpy(),   # û(X) za 2019
            "u_cal": predict(f"u_hat_{name}", cal_df),          # û(X) na 'cal'
            "e_cal": y_cal - predict(name, cal_df),             # prave greške Y - f(X) na 'cal'
        }
        print(f"{name}: predviđanja učitana")

    return pop[TARGET].to_numpy(), design_matrix(pop), models


def choose_pis(models, N, n):
    """π za sva tri pravila i svaki model; τ, c, r se biraju jednom po (model, n)."""
    frac = n / N   # budžet na 2018 kao udeo populacije 2019
    pi_unif = make_pi("uniform", n, N)

    pis, params = {}, []
    for name, m in models.items():
        tau = choose_tau(m["u_cal"], m["e_cal"], frac)
        c, _ = choose_c(m["u_cal"], m["e_cal"], frac, seed=SEED)
        r = choose_r(m["u_hat"], n, c)
        pis[name] = {
            "uniform": pi_unif,
            "active": make_pi("active", n, N, m["u_hat"], tau=tau),
            "robust": make_pi("robust", n, N, m["u_hat"], r=r),
        }
        params.append({"model": name, "n": n, "tau": tau, "c": c, "r": r})
        print(f"  {name}: tau = {tau:.2f}, c = {c:.3g}, r = {r:.2f}")
    return pi_unif, pis, params


def make_row(method, model, n, trial, result, xi, theta):
    est, lower, upper = result
    return {"method": method, "model": model, "n": n, "trial": trial,
            "estimate": est, "lower": lower, "upper": upper,
            "covered": lower <= theta <= upper, "width": upper - lower,
            "n_lab": int(xi.sum())}


def run(y, X_greg, models, n_values, n_trials):
    N = len(y)
    theta = y.mean()   # prava srednja vrednost populacije, θ*
    rows, params = [], []
    times = {"tune": 0.0, "loop": 0.0}

    for n in n_values:
        print(f"\nn = {n}")
        start = time.time()
        pi_unif, pis, p = choose_pis(models, N, n)
        params += p
        times["tune"] += time.time() - start

        start = time.time()
        for trial in range(n_trials):
            U = np.random.default_rng([SEED, n, trial]).random(N)

            # klasične ocene: uniformni uzorak, ne zavise od modela
            xi = (U < pi_unif).astype(int)
            rows.append(make_row("sample_mean", "none", n, trial, sample_mean(y, xi), xi, theta))
            rows.append(make_row("greg", "none", n, trial, greg(X_greg, y, xi, pi_unif), xi, theta))

            # ML-assisted: jedna ocena, tri pravila za π, svaki model sa svojim û
            for name, m in models.items():
                for rule in RULES:
                    pi = pis[name][rule]
                    xi = (U < pi).astype(int)
                    rows.append(make_row(rule, name, n, trial, ml_assisted(m["yhat"], y, xi, pi), xi, theta))

        times["loop"] += time.time() - start
        print(f"  {n_trials} ponavljanja: {time.time() - start:.0f} s")

    return pd.DataFrame(rows), pd.DataFrame(params), times


def summarize(results, theta):
    results = results.assign(error=results["estimate"] - theta)
    return results.groupby(["method", "model", "n"]).agg(
        bias=("error", "mean"),
        width=("width", "mean"),
        coverage=("covered", "mean"),
        n_lab=("n_lab", "mean"),
    ).reset_index()


if __name__ == "__main__":
    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else N_TRIALS
    suffix = "" if n_trials == N_TRIALS else "_small"
    RESULTS_DIR.mkdir(exist_ok=True)

    y, X_greg, models = load_inputs()
    print(f"populacija N = {len(y)}, θ* = {y.mean():,.0f}")

    results, params, times = run(y, X_greg, models, N_VALUES, n_trials)
    results.to_csv(RESULTS_DIR / f"main{suffix}.csv", index=False)
    params.to_csv(RESULTS_DIR / f"sampling_params{suffix}.csv", index=False)

    # brza provera: širina i pokrivenost po n (model boosting + klasične ocene)
    summary = summarize(results, y.mean())
    show = summary[summary["model"].isin(["none", "boosting"])]
    pd.set_option("display.width", 120)
    print("\nprosečna širina intervala:")
    print(show.pivot(index="method", columns="n", values="width").round(0))
    print("\npokrivenost:")
    print(show.pivot(index="method", columns="n", values="coverage").round(3))

    # vreme za N_TRIALS: izbor τ, c, r ne zavisi od broja ponavljanja, petlja raste linearno
    total = times["tune"] + times["loop"]
    full = times["tune"] + times["loop"] * N_TRIALS / n_trials
    print(f"\nvreme: {total:.0f} s (izbor τ/c/r {times['tune']:.0f} s, petlja {times['loop']:.0f} s)")
    print(f"procena za {N_TRIALS} ponavljanja: {full / 60:.1f} min")