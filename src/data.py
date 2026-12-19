"""Učitavanje i priprema podataka iz američkog ACS (American Community Survey)

Biblioteka folktables preuzima datoteku za svaku godinu sa census.gov 

Kako se koristi ovaj fajl:
    from src.data import load_year, FEATURES, TARGET
    train = load_year(2018)   # podaci za treniranje
    pop = load_year(2019)     # populacija
"""
from pathlib import Path

import pandas as pd
from folktables import ACSDataSource
from folktables.acs import adult_filter

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Features su: godine, tip zaposlenja, nivo obrazovanja, bračni status, zanimanje, mesto rođenja, radni sati nedeljno, pol i rasa.
FEATURES = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "WKHP", "SEX", "RAC1P"]
# Target je: prihod (zarada) u dolarima.
TARGET = "PINCP"


def load_year(year: int, state: str = "CA"):
    """Filtirani podaci o osobama za jednu godinu: FEATURES + TARGET + PWGTP.

    Neki ljudi su filtrirani iz folktables-ovog ACSIncome zadatka: godine > 16, zarada > 100 USD,
    radi > 0 sati nedeljno. Za razliku od ACSIncome, zarada ostaje broj u USD (nema oznake "zarađuje preko 50k" da/ne), stavljena u dolare te godine po ADJINC.
    """
    source = ACSDataSource(
        survey_year=str(year), horizon="1-Year", survey="person", root_dir=str(DATA_DIR)
    )
    raw = source.get_data(states=[state], download=True)  # uses data/ if already there
    df = adult_filter(raw).copy()
    df[TARGET] = df[TARGET] * df["ADJINC"] / 1_000_000
    return df[FEATURES + [TARGET, "PWGTP"]].reset_index(drop=True)
