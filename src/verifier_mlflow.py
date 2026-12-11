import json
import os
from pathlib import Path
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "artifacts" / "mlflow"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

def main():
    selection = json.loads(
        (OUT / "selection.json").read_text(
            encoding="utf-8"
        )
    )

    model_uri = selection["model_uri"]

    seuil = selection["seuil_decision"]

    mlflow.set_tracking_uri(TRACKING_URI)

    print("Chargement du modèle :", model_uri)

    model = mlflow.sklearn.load_model(model_uri)

    X = pd.read_csv(
        OUT / "entrees_reference_validation.csv",
        dtype={"code_postal": "string"}
    )

    reference = pd.read_csv(
        OUT / "predictions_reference_validation.csv"
    )

    X = X.drop(columns=["colis_id"])

    probabilites = model.predict_proba(X)[:, 1]

    alertes = (
        probabilites >= seuil
    ).astype(int)

    memes_probabilites = np.allclose(
        probabilites,
        reference["proba_retard"].to_numpy(),
        atol=1e-12,
        rtol=0
    )

    memes_alertes = np.array_equal(
        alertes,
        reference["alerte"].to_numpy()
    )

    print("\n==============================")
    print("VERIFICATION DU MODELE")
    print("==============================")
    print("Run ID :", selection["run_id"])
    print("URI :", model_uri)
    print("Nombre de prédictions :", len(X))
    print(
        "Probabilités identiques :",
        memes_probabilites
    )

    print(
        "Alertes identiques :",
        memes_alertes
    )

    if memes_probabilites and memes_alertes:
        print("\nSUCCES : modèle correctement rechargé.")

    else:
        raise RuntimeError(
            "Les prédictions sont différentes."
        )

if __name__ == "__main__":
    main()