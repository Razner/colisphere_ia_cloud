"""Fonctions communes aux scripts J2 : données de validation, modèles, seuils."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# Le pipeline J1 a été sauvegardé avec "from colisphere_features import ...".
# Il faut donc que src/ soit importable pour le recharger.
sys.path.insert(0, str(ROOT / "src"))

from colisphere_features import (  # noqa: E402
    REQUEST_COLUMNS,
    TARGET,
    charger_demandes,
    decouper_chronologiquement,
    sha256_file,
    DATA,
)

URI = "http://127.0.0.1:5000"
NOM = "Colisphere-Retard"
SORTIE = ROOT / "artifacts" / "j2"
SORTIE.mkdir(parents=True, exist_ok=True)

# Les trois candidats : le meilleur de chaque famille sur la validation (J1).
# Ordre = numéro de version voulu.
CANDIDATS = [
    {"run_name": "logreg_C_0.1", "famille": "regression_logistique"},
    {"run_name": "hgb_200", "famille": "gradient_boosting"},
    {"run_name": "rf_300_leaf10", "famille": "random_forest"},
]

PERIODE_VALIDATION = "2026-05-01 / 2026-05-31"


def run_ids_j1() -> dict:
    """run_name -> run_id, pour le dernier lot complet d'essais J1."""
    tab = pd.read_csv(ROOT / "artifacts" / "mlflow" / "comparaison_runs.csv")
    return dict(zip(tab["run_name"], tab["run_id"]))


def model_id_du_run(run_id: str) -> str:
    """Retrouve le Logged Model (Model ID) créé par un run."""
    exp = mlflow.get_run(run_id).info.experiment_id
    for m in mlflow.search_logged_models(experiment_ids=[exp], output_format="list"):
        if m.source_run_id == run_id:
            return m.model_id
    raise RuntimeError(f"Aucun modèle journalisé pour le run {run_id}")


def candidats() -> list[dict]:
    ids = run_ids_j1()
    out = []
    for c in CANDIDATS:
        run_id = ids[c["run_name"]]
        out.append({**c, "run_id": run_id, "model_id": model_id_du_run(run_id)})
    return out


def seuil_du_run(client, run_id: str) -> float:
    """Le seuil de décision a été journalisé comme métrique pendant J1."""
    return float(client.get_run(run_id).data.metrics["seuil_decision"])


def donnees_validation():
    """Validation de mai : X (10 colonnes de demande), y, et le DataFrame complet."""
    df = charger_demandes()
    _, val, _ = decouper_chronologiquement(df)  # le test final n'est pas utilisé
    return val[REQUEST_COLUMNS].copy(), val[TARGET].astype(int).to_numpy(), val


def empreinte_donnees() -> str:
    return sha256_file(DATA)


def charger_modele(uri: str):
    return mlflow.sklearn.load_model(uri)


def proba_retard(model, X) -> np.ndarray:
    """Probabilité de la classe 1 (retard), repérée avec classes_."""
    col = list(model.classes_).index(1)
    return model.predict_proba(X)[:, col]
