"""
Tri eksperimenta, svi sa modelom boosting i populacijom ACS CA 2019:

A. double_dip  -- model se trenira na samim uzorkovanim jedinicama
     pretrained  model iz 2018 (isto kao 'uniform' u main.csv)
     in_sample   boosting treniran na uzorku, predviđanja za sve, bez cross-fitting-a
     crossfit    2-fold cross-fitting: uzorak se deli na dva dela, svaki deo dobija
                 predviđanja modela treniranog na DRUGOM delu; neuzorkovane jedinice
                 dobijaju prosek oba modela
   Ovde se model trenira u svakom ponavljanju, pa je sporo: manje n i manje ponavljanja.

B. bad_f       -- beskorisan model f: predviđanja boosting-a izmešana preko populacije
     sample_mean, uniform (dobar f), uniform_bad_f (izmešan f)
   Ocena koristi λ = 1 (bez PPI++), pa loš f može dati ŠIRI interval od proseka uzorka.

C. bad_u       -- û se pokvari POSLE podešavanja: τ i c su izabrani na 2018 sa dobrim û
                  (results/sampling_params.csv), a na 2019 se koristi izmešan û
     uniform, active, robust (dobar û, kao u main.csv), active_bad_u, robust_bad_u
     robust_c10, robust_bad_u_c10: isto, ali sa velikim c = 10 (jako nepoverenje u û)
   Napomena: r se bira samo iz û na 2019 (bez Y), a mešanje ne menja raspodelu û,
   pa r ostaje isto; robust štiti samo onoliko koliko je c već veliko.

Svi metodi dele iste slučajne brojeve kao simulate.py: U = default_rng([SEED, n, trial]),
ξ = U < π. Zato su redovi pretrained / uniform / active / robust identični onima u main.csv
(provera u notebook-u).

Pokretanje iz korena repozitorijuma (posle python -m src.models i python -m src.simulate):
    python -m src.hurts            # A: 200 ponavljanja, B i C: 1000
    python -m src.hurts 20         # brza proba: A sa 20 ponavljanja -> hurts_small.csv
"""
import pickle
import sys
import time

import numpy as np
import pandas as pd
import xgboost

from src.data import DATA_DIR, load_year, TARGET
from src.estimators import sample_mean, ml_assisted, make_pi, choose_r
from src.models import MODELS_DIR, RESULTS_DIR, SEED, feature_matrix
from src.simulate import make_row


MODEL = "boosting"

# A (treniranje u svakom ponavljanju)
REFIT_N_VALUES = [250, 1000, 5000]
REFIT_TRIALS = 200

# B i C (bez treniranja, brzo)
N_VALUES = [250, 500, 1000, 2000, 5000]
N_TRIALS = 1000
HIGH_C = 10.0   # c pri kome je r ≈ 0.9 (skoro uniformno)


def load_inputs():
    pop = load_year(2019)
    predictions = pd.read_parquet(DATA_DIR / "predictions_2019.parquet")
    if len(predictions) != len(pop):
        raise ValueError("predictions_2019.parquet ne odgovara load_year(2019); pokrenuti python -m src.models")

    with open(MODELS_DIR / "columns.pickle", "rb") as f:
        columns = pickle.load(f)
    with open(MODELS_DIR / f"{MODEL}.pickle", "rb") as f:
        pretrained = pickle.load(f)

    # τ i c izabrani na 2018 sa dobrim û (python -m src.simulate)
    params = pd.read_csv(RESULTS_DIR / "sampling_params.csv")
    params = params[params["model"] == MODEL].set_index("n")[["tau", "c"]]

    return {
        "y": pop[TARGET].to_numpy(),
        "X": feature_matrix(pop, columns).to_numpy(dtype=np.float32),
        "yhat": predictions[MODEL].to_numpy(),
        "u_hat": predictions[f"u_hat_{MODEL}"].to_numpy(),
        "xgb_params": pretrained.get_params(),   # isti hiperparametri kao model iz 2018
        "params": params,
    }


# ---------------------------------------------------------------------------
# A. Treniranje na uzorku: bez i sa cross-fitting-om
# ---------------------------------------------------------------------------

def fit_predict(xgb_params, X_train, y_train, X_all):
    model = xgboost.XGBRegressor(**xgb_params)
    model.fit(X_train, y_train)
    return model.predict(X_all).astype(float)


def crossfit_yhat(xgb_params, X, y, lab, fold):
    """2-fold cross-fitting; lab = indeksi uzorkovanih, fold = 0/1 za svaki od njih."""
    part0, part1 = lab[fold == 0], lab[fold == 1]
    pred0 = fit_predict(xgb_params, X[part0], y[part0], X)   # model treniran na delu 0
    pred1 = fit_predict(xgb_params, X[part1], y[part1], X)   # model treniran na delu 1

    yhat = (pred0 + pred1) / 2      # neuzorkovane jedinice: prosek
    yhat[part0] = pred1[part0]      # jedinice iz dela 0 dobijaju model koji ih nije video
    yhat[part1] = pred0[part1]
    return yhat


def run_double_dip(y, X, yhat, xgb_params, n_values, n_trials):
    N = len(y)
    theta = y.mean()
    rows = []
    for n in n_values:
        pi = make_pi("uniform", n, N)
        start = time.time()
        for trial in range(n_trials):
            U = np.random.default_rng([SEED, n, trial]).random(N)
            xi = (U < pi).astype(int)
            lab = np.flatnonzero(xi)
            fold = np.random.default_rng([SEED, n, trial, 1]).integers(0, 2, size=len(lab))

            yhat_in = fit_predict(xgb_params, X[lab], y[lab], X)
            yhat_cf = crossfit_yhat(xgb_params, X, y, lab, fold)

            for method, f in [("pretrained", yhat), ("in_sample", yhat_in), ("crossfit", yhat_cf)]:
                row = make_row(method, MODEL, n, trial, ml_assisted(f, y, xi, pi), xi, theta)
                rows.append({"experiment": "double_dip", **row, "theta": theta})

            if trial == 0:
                print(f"  n = {n}: jedno ponavljanje {time.time() - start:.1f} s, "
                      f"procena za {n_trials}: {(time.time() - start) * n_trials / 60:.0f} min")
        print(f"  n = {n}: {n_trials} ponavljanja za {(time.time() - start) / 60:.1f} min")
    return rows


# ---------------------------------------------------------------------------
# B i C. Loš f i loš û (izmešani preko populacije)
# ---------------------------------------------------------------------------

def run_bad_models(y, yhat, u_hat, params, n_values, n_trials):
    N = len(y)
    theta = y.mean()
    # izmešani nizovi: ista raspodela vrednosti, ali bez veze sa X (i sa Y)
    yhat_bad = np.random.default_rng([SEED, 1]).permutation(yhat)
    u_bad = np.random.default_rng([SEED, 2]).permutation(u_hat)

    rows, used = [], []
    for n in n_values:
        tau, c = params.loc[n, "tau"], params.loc[n, "c"]
        r = choose_r(u_hat, n, c)
        r_bad = choose_r(u_bad, n, c)
        r_high = choose_r(u_hat, n, HIGH_C)
        r_bad_high = choose_r(u_bad, n, HIGH_C)
        pis = {
            "uniform": make_pi("uniform", n, N),
            "active": make_pi("active", n, N, u_hat, tau=tau),
            "robust": make_pi("robust", n, N, u_hat, r=r),
            "active_bad_u": make_pi("active", n, N, u_bad, tau=tau),
            "robust_bad_u": make_pi("robust", n, N, u_bad, r=r_bad),
            "robust_c10": make_pi("robust", n, N, u_hat, r=r_high),
            "robust_bad_u_c10": make_pi("robust", n, N, u_bad, r=r_bad_high),
        }
        used.append({"n": n, "tau": tau, "c": c, "r": r, "r_bad_u": r_bad,
                     "r_c10": r_high, "r_bad_u_c10": r_bad_high})
        print(f"  n = {n}: tau = {tau:.2f}, c = {c:.3g}, r = {r:.2f}, r (loš û) = {r_bad:.2f}, "
              f"r (c = {HIGH_C:g}) = {r_high:.2f}")

        for trial in range(n_trials):
            U = np.random.default_rng([SEED, n, trial]).random(N)

            # B: uniformni uzorak, dobar i izmešan f
            pi = pis["uniform"]
            xi = (U < pi).astype(int)
            for method, result in [("sample_mean", sample_mean(y, xi)),
                                   ("uniform", ml_assisted(yhat, y, xi, pi)),
                                   ("uniform_bad_f", ml_assisted(yhat_bad, y, xi, pi))]:
                model = "none" if method == "sample_mean" else MODEL
                rows.append({"experiment": "bad_f", **make_row(method, model, n, trial, result, xi, theta), "theta": theta})

            # C: isti dobar f, pravila za π sa dobrim i izmešanim û
            for method, pi in pis.items():
                xi = (U < pi).astype(int)
                result = ml_assisted(yhat, y, xi, pi)
                rows.append({"experiment": "bad_u", **make_row(method, MODEL, n, trial, result, xi, theta), "theta": theta})

    return rows, pd.DataFrame(used)


if __name__ == "__main__":
    refit_trials = int(sys.argv[1]) if len(sys.argv) > 1 else REFIT_TRIALS
    small = refit_trials != REFIT_TRIALS
    suffix = "_small" if small else ""
    n_trials = 100 if small else N_TRIALS
    RESULTS_DIR.mkdir(exist_ok=True)

    inp = load_inputs()
    print(f"populacija N = {len(inp['y'])}, θ* = {inp['y'].mean():,.0f}")

    print("\nB i C: izmešan f i izmešan û")
    start = time.time()
    rows_bad, used = run_bad_models(inp["y"], inp["yhat"], inp["u_hat"], inp["params"], N_VALUES, n_trials)
    print(f"  gotovo za {time.time() - start:.0f} s")

    print("\nA: treniranje na uzorku (sporo)")
    rows_dip = run_double_dip(inp["y"], inp["X"], inp["yhat"], inp["xgb_params"], REFIT_N_VALUES, refit_trials)

    results = pd.DataFrame(rows_dip + rows_bad)
    results.to_csv(RESULTS_DIR / f"hurts{suffix}.csv", index=False)
    used.to_csv(RESULTS_DIR / f"hurts_params{suffix}.csv", index=False)

    # brza provera
    summary = (results.groupby(["experiment", "method", "n"])
                      .agg(width=("width", "mean"), coverage=("covered", "mean"))
                      .reset_index())
    pd.set_option("display.width", 120)
    for exp, d in summary.groupby("experiment"):
        print(f"\n{exp}: prosečna širina / pokrivenost")
        print(d.pivot(index="method", columns="n", values="width").round(0))
        print(d.pivot(index="method", columns="n", values="coverage").round(3))