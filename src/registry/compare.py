"""M02 D : compare les versions sur la même validation (mai), sans réentraîner."""
import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.registry.outils import (SORTIE, charger_modele, donnees_validation,
                                 proba_retard, seuil_du_run)

uri = "http://127.0.0.1:5000"
mlflow.set_tracking_uri(uri)
client = MlflowClient(tracking_uri=uri)
name = "Colisphere-Retard"

# Seuil commun : celui du champion provisoire (version 1).
VERSION_REFERENCE = "1"
MIN_EFFECTIF = 100  # en dessous, on signale un effectif faible

# Segments connus à la demande. Bornes : tranches de J1 (charge) et
# terciles de l'entraînement (congestion). Météo et dépôt : catégories du jeu.
SEGMENTS = {
    "charge_depot": ("charge_depot_pct", [0, 63, 79, 100],
                     ["charge<=63", "charge 64-79", "charge>79"]),
    "congestion": ("indice_congestion", [-1, 35, 49, 100],
                   ["congestion<=35", "congestion 36-49", "congestion>49"]),
    "meteo": ("meteo_zone", None, None),
    "depot": ("depot_id", None, None),
}


def evaluate_model(model, X, y_true, seuil):
    """Métriques globales d'un modèle sur la validation, au seuil donné."""
    proba = proba_retard(model, X)
    y_pred = (proba >= seuil).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    alertes = int(tp + fp)
    return {
        "seuil": round(float(seuil), 6),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "alertes": alertes,
        "taux_alertes": alertes / len(y_true),
    }, proba


def colonne_segment(val: pd.DataFrame, cle: str):
    col, bornes, etiquettes = SEGMENTS[cle]
    if bornes is None:
        return val[col].astype(str)
    return pd.cut(val[col], bins=bornes, labels=etiquettes).astype(str)


def evaluer_segments(version, mode, seuil, proba, y, val):
    lignes = []
    pred = (proba >= seuil).astype(int)
    for cle in SEGMENTS:
        seg = colonne_segment(val, cle).to_numpy()
        for valeur in sorted(set(seg)):
            m = seg == valeur
            n, retards = int(m.sum()), int(y[m].sum())
            alertes = int(pred[m].sum())
            if retards > 0:
                rappel = recall_score(y[m], pred[m], zero_division=0)
            else:
                rappel = np.nan  # aucun retard : le rappel n'a pas de sens
            note = []
            if n < MIN_EFFECTIF:
                note.append("effectif faible")
            if retards == 0:
                note.append("aucun retard")
            lignes.append({
                "version": version, "seuil_mode": mode, "segment": cle,
                "valeur": valeur, "effectif": n, "retards": retards,
                "rappel": rappel, "alertes": alertes,
                "taux_alertes": alertes / n if n else np.nan,
                "remarque": ", ".join(note),
            })
    return lignes


def main():
    X, y, val = donnees_validation()
    versions = sorted(client.search_model_versions(f"name='{name}'"),
                      key=lambda v: int(v.version))
    modeles, seuils = {}, {}
    for v in versions:
        modeles[v.version] = charger_modele(f"models:/{name}/{v.version}")
        seuils[v.version] = seuil_du_run(client, v.run_id)
    seuil_commun = seuils[VERSION_REFERENCE]

    globaux, segments = [], []
    for v, model in modeles.items():
        for mode, seuil in (("propre", seuils[v]), ("commun", seuil_commun)):
            res, proba = evaluate_model(model, X, y, seuil)
            globaux.append({"version": v, "seuil_mode": mode, **res})
            segments += evaluer_segments(v, mode, seuil, proba, y, val)

    g = pd.DataFrame(globaux)
    s = pd.DataFrame(segments)
    g.to_csv(SORTIE / "comparaison_globale.csv", index=False)
    s.to_csv(SORTIE / "comparaison_segments.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"Validation : {len(y)} lignes, {int(y.sum())} retards. Seuil commun : {seuil_commun:.4f}")
    print(g.round(4).to_string(index=False))
    print()
    print(s[s.seuil_mode == "propre"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
