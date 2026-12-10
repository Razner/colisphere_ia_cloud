from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "livraisons.csv"
ARTIFACTS = ROOT / "artifacts"

SEED = 42

DATE_COLS = ["date_demande", "creneau_debut", "creneau_fin"]
CAT_COLS = ["depot_id", "code_postal", "meteo_zone"]
NUM_RAW_COLS = ["poids_kg", "distance_km", "indice_congestion", "charge_depot_pct"]
REQUEST_COLUMNS = ["date_demande", "depot_id", "code_postal", "poids_kg", "distance_km",
                   "creneau_debut", "creneau_fin", "meteo_zone", "indice_congestion",
                   "charge_depot_pct"]

TARGET = "is_late"
LEAK_COL = "actual_delivery_at"  
ID_COL = "colis_id"              

TRAIN_END = pd.Timestamp("2026-05-01", tz="UTC") 
VAL_END = pd.Timestamp("2026-06-01", tz="UTC")    

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def charger_demandes(path: Path = DATA) -> pd.DataFrame:
    """Lit le CSV source (jamais modifié) en gardant les zéros initiaux des codes postaux."""
    df = pd.read_csv(path, dtype={"code_postal": "string"})
    for c in DATE_COLS + [LEAK_COL]:
        df[c] = pd.to_datetime(df[c], utc=True)
    return df


def decouper_chronologiquement(df: pd.DataFrame):
    """Trois périodes disjointes et ordonnées dans le temps (aucun mélange aléatoire)."""
    d = df["date_demande"]
    return df[d < TRAIN_END], df[(d >= TRAIN_END) & (d < VAL_END)], df[d >= VAL_END]


class FeatureBuilder(BaseEstimator, TransformerMixin):
    OUT_COLS = ["depot_id", "code_postal", "meteo_zone", "poids_kg", "distance_km",
                "indice_congestion", "charge_depot_pct", "duree_creneau_min",
                "delai_avant_creneau_h", "heure_demande", "heure_creneau_debut",
                "heure_creneau_fin"]

    def fit(self, X, y=None):
        self._verifier(X)
        self.n_features_in_ = len(REQUEST_COLUMNS)
        self.feature_names_in_ = np.array(REQUEST_COLUMNS, dtype=object)
        return self

    @staticmethod
    def _verifier(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureBuilder attend un DataFrame pandas.")
        manquantes = [c for c in REQUEST_COLUMNS if c not in X.columns]
        if manquantes:
            raise ValueError(f"Colonnes manquantes dans la demande : {manquantes}")

    def transform(self, X):
        self._verifier(X)
        X = X[REQUEST_COLUMNS]
        dem, deb, fin = (pd.to_datetime(X[c], utc=True) for c in DATE_COLS)
        out = pd.DataFrame(index=X.index)
        out["depot_id"] = X["depot_id"].astype(str)
        out["code_postal"] = X["code_postal"].astype(str).str.zfill(5)
        out["meteo_zone"] = X["meteo_zone"].astype(str)
        for c in NUM_RAW_COLS:
            out[c] = X[c].astype(float)
        out["duree_creneau_min"] = (fin - deb).dt.total_seconds() / 60
        out["delai_avant_creneau_h"] = (deb - dem).dt.total_seconds() / 3600
        out["heure_demande"] = dem.dt.hour
        out["heure_creneau_debut"] = deb.dt.hour
        out["heure_creneau_fin"] = fin.dt.hour
        return out[self.OUT_COLS]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.OUT_COLS, dtype=object)
