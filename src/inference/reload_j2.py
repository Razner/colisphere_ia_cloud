"""Recharge un modèle depuis MLflow et affiche une prédiction (sans réentraîner).

Usage :
  python -m src.inference.reload_j2                              # version 1
  python -m src.inference.reload_j2 models:/<model_id>           # un Logged Model
  python -m src.inference.reload_j2 models:/Colisphere-Retard@challenger
"""
import sys

import mlflow

from src.registry.outils import URI, charger_modele, donnees_validation, proba_retard

mlflow.set_tracking_uri(URI)

uri = sys.argv[1] if len(sys.argv) > 1 else "models:/Colisphere-Retard/1"

X, y, val = donnees_validation()
# Une livraison de validation connue : la première de mai.
X1 = X.iloc[[0]]

model = charger_modele(uri)
print("modèle        :", uri)
print("colis_id      :", val["colis_id"].iloc[0])
print("classe prédite:", model.predict(X1)[0])
print("proba retard  :", round(float(proba_retard(model, X1)[0]), 6))
print("retard réel   :", y[0])
