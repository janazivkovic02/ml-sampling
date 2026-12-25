"""Treniranje 4 modela f(x) na podacima iz 2018: linearna regresija,
Random Forest, XGBoost i MLP (PyTorch).

Ciljna promenljiva je PINCP u dolarima.

Podela 2018 (jednom, fiksni seed):
    fit  60%  treniranje modela f (5-fold CV unutar ovog dela)
    u    20%  treniranje modela nesigurnosti û(x) na |Y - f(X)|
    cal  20%  izbor tau; ni f ni û nisu videli ove redove

Treniranje se pokreće iz 02_training.ipynb, a fino podešavanje iz 04_transfer_indiana.ipynb.
"""
import copy
import pickle
from pathlib import Path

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
from sklearn.model_selection import train_test_split
from torch.optim import Adam
from torch.utils.data import TensorDataset, DataLoader

from src.data import TARGET

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

MODEL_NAMES = ["linear", "rf", "boosting", "mlp"]
SEED = 7
N_FOLDS = 5

NUMERIC = ["AGEP", "WKHP", "SCHL"]
LOW_CARD = ["COW", "MAR", "SEX", "RAC1P"]

# MLP
MLP_HIDDEN_SIZES = [32, 64, 128]
LEARNING_RATE = 0.001
BATCH_SIZE = 256
N_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 5
EPS = 1e-5

# fino podešavanje MLP-a na malom uzorku iz druge države
FT_LEARNING_RATE = 0.0001   # 10 puta manje nego za Kaliforniju, da se težine ne udalje previše
FT_BATCH_SIZE = 32
FT_N_EPOCHS = 200

MIN_STRATUM = 10  # minimum redova po strati za stratifikovanu podelu 2018


def categories(df):
    # OCCP // 100 -> grupa zanimanja (~100 grupa)
    cat = df[LOW_CARD].astype(int).astype(str)
    cat["OCCP_GRUPA"] = (df["OCCP"] // 100).astype(int).astype(str)
    return cat


def feature_matrix(df, columns=None):
    dummies = pd.get_dummies(categories(df), drop_first=True)
    X = pd.concat([df[NUMERIC], dummies], axis=1).astype(float)

    # za fit/u/cal i 2019 koristim kolone napravljene na delu fit iz 2018
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X


def split_2018(df):
    # stratifikujem po grupi zanimanja (najviše kategorija, tu je rizik da neka nedostaje)
    strata = categories(df)["OCCP_GRUPA"]
    counts = strata.map(strata.value_counts())
    strata = strata.where(counts >= MIN_STRATUM, "retko").to_numpy()

    idx = np.arange(len(df))
    fit, rest = train_test_split(idx, train_size=0.6, stratify=strata, random_state=SEED)
    u, cal = train_test_split(rest, train_size=0.5, stratify=strata[rest], random_state=SEED)
    return {"fit": np.sort(fit), "u": np.sort(u), "cal": np.sort(cal)}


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

    # istorija za krive učenja (u standardizovanim jedinicama):
    # train_* po paketiću, val_* na kraju svake epohe; *_step je redni broj koraka (paketića)
    history = {"train_step": [], "train_mse": [], "train_mae": [],
               "val_step": [], "val_mse": [], "val_mae": [], "best_step": None}
    step = 0

    for epoch in range(N_EPOCHS):
        model.train()
        for x_batch, y_batch in train_loader:
            y_pred = model(x_batch)
            loss = nn.functional.mse_loss(y_pred, y_batch.view(-1, 1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            step += 1
            history["train_step"].append(step)
            history["train_mse"].append(loss.item())
            history["train_mae"].append(nn.functional.l1_loss(y_pred, y_batch.view(-1, 1)).item())

        model.eval()
        with torch.no_grad():
            val_pred = model(X_valid)
            val_loss = nn.functional.mse_loss(val_pred, y_valid.view(-1, 1)).item()
            val_mae = nn.functional.l1_loss(val_pred, y_valid.view(-1, 1)).item()
        history["val_step"].append(step)
        history["val_mse"].append(val_loss)
        history["val_mae"].append(val_mae)

        # rano zaustavljanje; pamtim težine iz najbolje epohe
        if best_val_loss > val_loss + EPS:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            history["best_step"] = step
            steps_since_improvement = 0
        else:
            steps_since_improvement += 1
            if steps_since_improvement == EARLY_STOPPING_PATIENCE:
                break

    # best_weights ostaje None samo ako validacioni gubitak nikad nije bio konačan broj (npr. NaN)
    if best_weights is None:
        raise RuntimeError("MLP nije naučio ništa: validacioni gubitak je bio NaN/inf u svim epohama.")
    model.load_state_dict(best_weights)
    return model, history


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
            model, _ = train_mlp(X_train, y_train, hidden_size)   # istorija iz CV-a nije potrebna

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
    model, history = train_mlp(scaler_X.transform(X), scaler_y.transform(y.reshape(-1, 1)).ravel(), best_hidden_size)
    return model, scaler_X, scaler_y, best_hidden_size, best_score, history


def fine_tune_mlp(df, name="mlp_in"):
    """Nastavlja treniranje MLP-a iz Kalifornije na malom uzorku df i čuva ga kao models/{name}.pth.

    Arhitektura, kolone i skaleri ostaju iz Kalifornije; menjaju se samo težine (svi slojevi).
    Od df se 20% koristi za rano zaustavljanje. Originalni mlp.pth se ne menja.
    """
    with open(MODELS_DIR / "columns.pickle", "rb") as f:
        columns = pickle.load(f)
    with open(MODELS_DIR / "mlp_scalers.pickle", "rb") as f:
        s = pickle.load(f)

    # isti skaleri kao za Kaliforniju, inače težine ne bi imale isto značenje
    X = s["scaler_X"].transform(feature_matrix(df, columns).to_numpy())
    y = s["scaler_y"].transform(df[TARGET].to_numpy().reshape(-1, 1))
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=SEED)
    X_valid, y_valid = torch.FloatTensor(X_valid), torch.FloatTensor(y_valid)

    torch.manual_seed(SEED)
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    train_loader = DataLoader(train_dataset, batch_size=FT_BATCH_SIZE, shuffle=True)

    # polazna tačka: težine iz Kalifornije
    model = RegressionModel(len(columns), s["hidden_size"])
    model.load_state_dict(torch.load(MODELS_DIR / "mlp.pth", weights_only=True))
    optimizer = Adam(model.parameters(), lr=FT_LEARNING_RATE)

    def valid_mse():
        model.eval()
        with torch.no_grad():
            return nn.functional.mse_loss(model(X_valid), y_valid).item()

    # epoha 0 = nepromenjen model; ako se validacija nikad ne popravi, ostaju te težine
    history = [valid_mse()]
    best_epoch = 0
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(1, FT_N_EPOCHS + 1):
        model.train()
        for x_batch, y_batch in train_loader:
            loss = nn.functional.mse_loss(model(x_batch), y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        history.append(valid_mse())
        if history[epoch] < history[best_epoch] - EPS:
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= EARLY_STOPPING_PATIENCE:
            break

    torch.save(best_weights, MODELS_DIR / f"{name}.pth")

    # validacioni RMSE po epohama, u dolarima
    valid_rmse = np.sqrt(history) * s["scaler_y"].scale_[0]
    return valid_rmse, best_epoch


def predict(name, df):
    with open(MODELS_DIR / "columns.pickle", "rb") as f:
        columns = pickle.load(f)
    X = feature_matrix(df, columns)

    if name not in ["mlp", "mlp_in"]:
        with open(MODELS_DIR / f"{name}.pickle", "rb") as f:
            model = pickle.load(f)
        return model.predict(X)

    with open(MODELS_DIR / "mlp_scalers.pickle", "rb") as f:
        s = pickle.load(f)
    model = RegressionModel(len(columns), s["hidden_size"])
    model.load_state_dict(torch.load(MODELS_DIR / f"{name}.pth", weights_only=True))
    y_predicted = predict_mlp(model, s["scaler_X"].transform(X.to_numpy()))
    return s["scaler_y"].inverse_transform(y_predicted.reshape(-1, 1)).ravel()