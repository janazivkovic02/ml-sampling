"""Treniranje 4 modela f(x) na podacima iz 2018: linearna regresija,
slučajne šume, XGBoost i MLP (PyTorch).

Ciljna promenljiva je PINCP u dolarima.

Podela 2018 (jednom, fiksni seed):
    fit  60%  treniranje modela f (5-fold CV unutar ovog dela)
    u    20%  treniranje modela nesigurnosti û(x) na |Y - f(X)|
    cal  20%  izbor tau i c; ni f ni û nisu videli ove redove

Pokretanje iz korena repozitorijuma:
    python -m src.models
"""
import copy
import pickle
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost
from sklearn import ensemble
from sklearn import linear_model
from sklearn import metrics
from sklearn import model_selection
from sklearn import pipeline
from sklearn import preprocessing
from torch.optim import Adam
from torch.utils.data import TensorDataset, DataLoader

from src.data import DATA_DIR, load_year, TARGET

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


MODEL_NAMES = ["linear", "rf", "boosting", "mlp"]
SEED = 7
N_FOLDS = 5

NUMERIC = ["AGEP", "WKHP", "SCHL"]
LOW_CARD = ["COW", "MAR", "SEX", "RAC1P"]

# MLP
MLP_HIDDEN_SIZES = [32, 64, 128]
LEARNING_RATE = 0.001
BATCH_SIZE = 256          # veći nego na vežbama (32) jer imamo ~100 000 redova
N_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 5
EPS = 1e-5


def split_2018(n_rows):
    perm = np.random.default_rng(SEED).permutation(n_rows)
    n_fit = int(0.6 * n_rows)
    n_u = int(0.2 * n_rows)
    return {
        "fit": np.sort(perm[:n_fit]),
        "u": np.sort(perm[n_fit:n_fit + n_u]),
        "cal": np.sort(perm[n_fit + n_u:]),
    }


def feature_matrix(df, columns=None):
    # OCCP ima ~500 kodova, POBP ~200: grupišemo ih da matrica ne bi bila prevelika
    # OCCP // 100 -> grupa zanimanja (~100 grupa)
    # POBP // 100 -> 0 SAD, 1 Evropa, 2 Azija, 3 Amerike, 4 Afrika, 5 Okeanija
    cat = df[LOW_CARD].astype(int).astype(str)
    cat["OCCP_GRUPA"] = (df["OCCP"] // 100).astype(int).astype(str)
    cat["POBP_REGION"] = (df["POBP"] // 100).astype(int).astype(str)

    dummies = pd.get_dummies(cat, drop_first=True)
    X = pd.concat([df[NUMERIC], dummies], axis=1).astype(float)

    # za 2019 koristimo iste kolone kao u 2018 (kategorija koje nema dobija nule)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X


def sklearn_models():
    linear = pipeline.Pipeline(steps=[
        ("scaler", preprocessing.StandardScaler()),
        ("linear", linear_model.LinearRegression()),
    ])
    forest = ensemble.RandomForestRegressor(n_estimators=100, max_features=0.3, n_jobs=-1, random_state=SEED)
    boosting = xgboost.XGBRegressor(objective="reg:squarederror", learning_rate=0.1, n_jobs=-1, random_state=SEED)

    # ime -> (model, mreža parametara)
    return {
        "linear": (linear, {}),
        "rf": (forest, {"min_samples_leaf": [2, 3, 5, 10]}),
        "boosting": (boosting, {"max_depth": [3, 5, 7], "n_estimators": [200, 500]}),
    }


class RegressionModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(RegressionModel, self).__init__()
        layers = [
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


def train_mlp(X, y, hidden_size):
    X_train, X_valid, y_train, y_valid = model_selection.train_test_split(X, y, test_size=0.1, random_state=SEED)

    torch.manual_seed(SEED)
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    X_valid, y_valid = torch.FloatTensor(X_valid), torch.FloatTensor(y_valid)

    model = RegressionModel(X.shape[1], hidden_size)
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    best_weights = None
    steps_since_improvement = 0

    for epoch in range(N_EPOCHS):
        model.train()
        for x_batch, y_batch in train_loader:
            y_pred = model(x_batch)
            loss = nn.functional.mse_loss(y_pred, y_batch.view(-1, 1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = nn.functional.mse_loss(model(X_valid), y_valid.view(-1, 1)).item()

        # rano zaustavljanje; pamtimo težine iz najbolje epohe
        if best_val_loss > val_loss + EPS:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            steps_since_improvement = 0
        else:
            steps_since_improvement += 1
            if steps_since_improvement == EARLY_STOPPING_PATIENCE:
                break

    # best_weights ostaje None samo ako validacioni gubitak nikad nije bio konačan broj (npr. NaN)
    if best_weights is None:
        raise RuntimeError("MLP nije naučio ništa: validacioni gubitak je bio NaN/inf u svim epohama.")
    model.load_state_dict(best_weights)
    return model


def predict_mlp(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.FloatTensor(X)).numpy().ravel()


def fit_mlp(X, y, kf):
    best_score = float("inf")
    best_hidden_size = None

    for hidden_size in MLP_HIDDEN_SIZES:
        mse_scores = []
        for train_indexes, test_indexes in kf.split(X):
            scaler_X = preprocessing.StandardScaler().fit(X[train_indexes])
            scaler_y = preprocessing.StandardScaler().fit(y[train_indexes].reshape(-1, 1))

            X_train = scaler_X.transform(X[train_indexes])
            y_train = scaler_y.transform(y[train_indexes].reshape(-1, 1)).ravel()
            model = train_mlp(X_train, y_train, hidden_size)

            y_predicted = predict_mlp(model, scaler_X.transform(X[test_indexes]))
            y_predicted = scaler_y.inverse_transform(y_predicted.reshape(-1, 1)).ravel()
            mse_scores.append(metrics.mean_squared_error(y[test_indexes], y_predicted))

        score = np.mean(mse_scores)
        print(f"  mlp hidden_size={hidden_size}: CV RMSE = {np.sqrt(score):,.0f}")
        if score < best_score:
            best_score = score
            best_hidden_size = hidden_size

    scaler_X = preprocessing.StandardScaler().fit(X)
    scaler_y = preprocessing.StandardScaler().fit(y.reshape(-1, 1))
    model = train_mlp(scaler_X.transform(X), scaler_y.transform(y.reshape(-1, 1)).ravel(), best_hidden_size)
    return model, scaler_X, scaler_y, best_hidden_size, best_score


# ---------------------------------------------------------------------------
# Treniranje svih modela i čuvanje
# ---------------------------------------------------------------------------

def train_all(df2018, max_rows=None):
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    split = split_2018(len(df2018))
    np.savez(MODELS_DIR / "split_2018.npz", fit=split["fit"], u=split["u"], cal=split["cal"])

    fit_df = df2018.iloc[split["fit"]]
    if max_rows is not None:                      # za brzu proveru
        fit_df = fit_df.sample(max_rows, random_state=SEED)

    X = feature_matrix(fit_df)
    y = fit_df[TARGET].to_numpy()
    with open(MODELS_DIR / "columns.pickle", "wb") as f:
        pickle.dump(list(X.columns), f)
    print(f"f se trenira na {X.shape[0]} redova, {X.shape[1]} kolona")

    kf = model_selection.KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rows = []

    for name, (model, params) in sklearn_models().items():
        grid = model_selection.GridSearchCV(model, param_grid=params, scoring="neg_mean_squared_error", cv=kf)
        grid.fit(X, y)
        mse = -grid.best_score_
        print(f"{name}: CV RMSE = {np.sqrt(mse):,.0f}, R2 = {1 - mse / y.var():.3f}, {grid.best_params_}")

        with open(MODELS_DIR / f"{name}.pickle", "wb") as f:
            pickle.dump(grid.best_estimator_, f)
        rows.append({"model": name, "best_params": grid.best_params_,
                     "cv_rmse": np.sqrt(mse), "cv_r2": 1 - mse / y.var()})

    model, scaler_X, scaler_y, hidden_size, mse = fit_mlp(X.to_numpy(), y, kf)
    print(f"mlp: CV RMSE = {np.sqrt(mse):,.0f}, R2 = {1 - mse / y.var():.3f}, hidden_size = {hidden_size}")
    torch.save(model.state_dict(), MODELS_DIR / "mlp.pth")
    with open(MODELS_DIR / "mlp_scalers.pickle", "wb") as f:
        pickle.dump({"scaler_X": scaler_X, "scaler_y": scaler_y, "hidden_size": hidden_size}, f)
    rows.append({"model": "mlp", "best_params": {"hidden_size": hidden_size},
                 "cv_rmse": np.sqrt(mse), "cv_r2": 1 - mse / y.var()})

    scores = pd.DataFrame(rows)
    scores.to_csv(RESULTS_DIR / "cv_scores.csv", index=False)
    return scores


def fit_uncertainty(df2018, name):
    split = dict(np.load(MODELS_DIR / "split_2018.npz"))
    with open(MODELS_DIR / "columns.pickle", "rb") as f:
        columns = pickle.load(f)

    u_df = df2018.iloc[split["u"]]
    X = feature_matrix(u_df, columns)
    errors = np.abs(u_df[TARGET].to_numpy() - predict(name, u_df))
    print(f"\nû za {name}: {X.shape[0]} redova; prosečna |Y - f(X)| = {errors.mean():,.0f}")

    model = xgboost.XGBRegressor(objective="reg:squarederror", learning_rate=0.1, n_jobs=-1, random_state=SEED)
    params = {"max_depth": [3, 5, 7], "n_estimators": [200, 500]}
    kf = model_selection.KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    grid = model_selection.GridSearchCV(model, param_grid=params, scoring="neg_mean_squared_error", cv=kf)
    grid.fit(X, errors)
    mse = -grid.best_score_
    print(f"  CV RMSE = {np.sqrt(mse):,.0f}, R2 = {1 - mse / errors.var():.3f}, {grid.best_params_}")

    with open(MODELS_DIR / f"u_hat_{name}.pickle", "wb") as f:
        pickle.dump(grid.best_estimator_, f)

    # provera na delu 'cal'
    cal_df = df2018.iloc[split["cal"]]
    cal_errors = np.abs(cal_df[TARGET].to_numpy() - predict(name, cal_df))
    u_hat = predict(f"u_hat_{name}", cal_df)
    cal_r2 = metrics.r2_score(cal_errors, u_hat)
    corr = np.corrcoef(u_hat, cal_errors)[0, 1]
    print(f"  cal: R2 = {cal_r2:.3f}, korelacija = {corr:.3f}, udeo û < 0: {(u_hat < 0).mean():.2%}")

    # da li veće û zaista znači veću grešku: prosečna greška po decilima û
    deciles = pd.qcut(u_hat, 10, labels=False)
    decile_means = pd.Series(cal_errors).groupby(deciles).mean()
    print("  prosečna |Y - f(X)| po decilima û:", " ".join(f"{m:,.0f}" for m in decile_means))

    row = {"model": name, "best_params": grid.best_params_, "cv_r2": 1 - mse / errors.var(),
           "cal_r2": cal_r2, "cal_corr": corr, "share_negative": (u_hat < 0).mean()}
    for d, m in enumerate(decile_means, start=1):
        row[f"decile_{d}"] = m
    return row


def fit_all_uncertainty(df2018):
    rows = [fit_uncertainty(df2018, name) for name in MODEL_NAMES]
    scores = pd.DataFrame(rows)
    scores.to_csv(RESULTS_DIR / "u_hat_scores.csv", index=False)
    return scores


def predict_2019():
    pop = load_year(2019)
    y = pop[TARGET].to_numpy()

    predictions = pd.DataFrame(index=pop.index)
    rows = []
    for name in MODEL_NAMES:
        predictions[name] = predict(name, pop)
        predictions[f"u_hat_{name}"] = predict(f"u_hat_{name}", pop)

        residuals = y - predictions[name].to_numpy()
        rows.append({
            "model": name,
            "r2_2019": metrics.r2_score(y, predictions[name]),
            "rmse_2019": np.sqrt(np.mean(residuals ** 2)),
            "mean_residual_2019": residuals.mean(),   # pomeranje 2018 -> 2019; ML-assisted ocena ga ispravlja
        })
        print(f"{name}: 2019 R2 = {rows[-1]['r2_2019']:.3f}, RMSE = {rows[-1]['rmse_2019']:,.0f}, "
              f"prosečan rezidual = {rows[-1]['mean_residual_2019']:,.0f}")

    predictions.to_parquet(DATA_DIR / "predictions_2019.parquet")

    cv = pd.read_csv(RESULTS_DIR / "cv_scores.csv")[["model", "cv_rmse", "cv_r2"]]
    scores = cv.merge(pd.DataFrame(rows), on="model", how="right")
    scores.to_csv(RESULTS_DIR / "model_scores.csv", index=False)
    return scores


def predict(name, df):
    with open(MODELS_DIR / "columns.pickle", "rb") as f:
        columns = pickle.load(f)
    X = feature_matrix(df, columns)

    if name != "mlp":
        with open(MODELS_DIR / f"{name}.pickle", "rb") as f:
            model = pickle.load(f)
        return model.predict(X)

    with open(MODELS_DIR / "mlp_scalers.pickle", "rb") as f:
        s = pickle.load(f)
    model = RegressionModel(len(columns), s["hidden_size"])
    model.load_state_dict(torch.load(MODELS_DIR / "mlp.pth", weights_only=True))
    y_predicted = predict_mlp(model, s["scaler_X"].transform(X.to_numpy()))
    return s["scaler_y"].inverse_transform(y_predicted.reshape(-1, 1)).ravel()


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "all"
    if command in ("all", "u_hat"):
        df2018 = load_year(2018)
        if command == "all":
            train_all(df2018)
        fit_all_uncertainty(df2018)
    predict_2019()
