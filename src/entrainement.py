import argparse
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score, average_precision_score,
                             roc_curve)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colisphere_features import (ARTIFACTS, DATA, REQUEST_COLUMNS, SEED, TARGET, TRAIN_END,  # noqa: E402
                                 VAL_END, FeatureBuilder, charger_demandes,
                                 decouper_chronologiquement, sha256_file)

CAT = ["depot_id", "code_postal", "meteo_zone"]
NUM = ["poids_kg", "distance_km", "indice_congestion", "charge_depot_pct",
       "duree_creneau_min", "delai_avant_creneau_h"]
HEURES = ["heure_demande", "heure_creneau_debut", "heure_creneau_fin"]
BETA = 2  
PRECISION_MIN = 0.50  


# ------------------------------------------------------------------ pipelines candidats
def _ohe():
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def prep_lineaire():
    """Modèle linéaire : standardisation + one-hot ; les heures (effet non monotone) sont en one-hot."""
    return ColumnTransformer([("num", StandardScaler(), NUM), ("cat", _ohe(), CAT + HEURES)])


def prep_arbres():
    """Modèles à base d'arbres : pas de mise à l'échelle ; heures laissées numériques."""
    return ColumnTransformer([("num", "passthrough", NUM + HEURES), ("cat", _ohe(), CAT)])


def pipeline(prep, modele):
    return Pipeline([("features", FeatureBuilder()), ("prep", prep), ("model", modele)])


def candidats():
    return {
        "naif_majoritaire": (pipeline(prep_lineaire(), DummyClassifier(strategy="most_frequent")),
                             {"strategy": "most_frequent"}),
        "logreg": (pipeline(prep_lineaire(), LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
                   {"C": 1.0, "max_iter": 1000, "solver": "lbfgs", "penalty": "l2"}),
        "random_forest": (pipeline(prep_arbres(), RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, max_features="sqrt", n_jobs=-1, random_state=SEED)),
            {"n_estimators": 300, "min_samples_leaf": 20, "max_features": "sqrt"}),
        "random_forest_profonde": (pipeline(prep_arbres(), RandomForestClassifier(
            n_estimators=300, min_samples_leaf=1, max_features="sqrt", n_jobs=-1, random_state=SEED)),
            {"n_estimators": 300, "min_samples_leaf": 1, "max_features": "sqrt",
             "role": "diagnostic de surapprentissage"}),
        "hist_gradient_boosting": (pipeline(prep_arbres(), HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50,
            l2_regularization=1.0, early_stopping=False, random_state=SEED)),
            {"learning_rate": 0.05, "max_iter": 200, "max_leaf_nodes": 15, "min_samples_leaf": 50,
             "l2_regularization": 1.0, "early_stopping": False}),
    }

def metriques(y, proba, seuil):
    pred = (proba >= seuil).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"seuil": round(float(seuil), 4),
            "precision": precision_score(y, pred, zero_division=0),
            "rappel": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "f2": fbeta_score(y, pred, beta=BETA, zero_division=0),
            "roc_auc": roc_auc_score(y, proba),
            "pr_auc": average_precision_score(y, proba),
            "taux_alerte": float(pred.mean()),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def seuil_rappel_max(y, proba, precision_min=PRECISION_MIN):
    grille = np.unique(np.quantile(proba, np.linspace(0.01, 0.99, 197)))
    prec = np.array([precision_score(y, (proba >= s).astype(int), zero_division=0) for s in grille])
    ok = np.where(prec >= precision_min)[0]
    return float(grille[ok.min()] if len(ok) else grille[int(np.argmax(prec))])


def arrondir(d, n=4):
    return {k: (round(v, n) if isinstance(v, float) else v) for k, v in d.items()}


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    df = charger_demandes()
    tr, va, te = decouper_chronologiquement(df)
    X_tr, y_tr = tr[REQUEST_COLUMNS], tr[TARGET].to_numpy()
    X_va, y_va = va[REQUEST_COLUMNS], va[TARGET].to_numpy()
    print(f"train={len(tr)}  validation={len(va)}  test(final, non utilisé)={len(te)}")
    tout_alerte = metriques(y_va, np.ones(len(y_va)), 0.5)

    resultats, modeles, probas_va, durees = [], {}, {}, {}
    for nom, (pipe, hp) in candidats().items():
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)  
        durees[nom] = time.perf_counter() - t0
        p_tr = pipe.predict_proba(X_tr)[:, 1]
        p_va = pipe.predict_proba(X_va)[:, 1]
        modeles[nom], probas_va[nom] = pipe, p_va
        s_opt = seuil_rappel_max(y_va, p_va)
        for jeu, y, p, seuil in [("train@0.5", y_tr, p_tr, 0.5), ("val@0.5", y_va, p_va, 0.5),
                                 ("val@seuil_P50", y_va, p_va, s_opt)]:
            resultats.append({"modele": nom, "jeu": jeu, **arrondir(metriques(y, p, seuil)),
                              "fit_s": round(durees[nom], 2)})
        print(f"{nom:26s} fit {durees[nom]:5.1f}s  AUC train={roc_auc_score(y_tr, p_tr):.3f} val={roc_auc_score(y_va, p_va):.3f}")
    res = pd.DataFrame(resultats)
    res.to_csv(out / "comparaison_modeles.csv", index=False)

    tscv = TimeSeriesSplit(n_splits=4)
    cv_rows = []
    for nom, (pipe, _) in candidats().items():
        if nom.startswith("naif"):
            continue
        aucs = []
        for i_fit, i_ev in tscv.split(X_tr):
            m = clone(pipe).fit(X_tr.iloc[i_fit], y_tr[i_fit])
            aucs.append(roc_auc_score(y_tr[i_ev], m.predict_proba(X_tr.iloc[i_ev])[:, 1]))
        cv_rows.append({"modele": nom, "auc_cv_chrono_moy": round(float(np.mean(aucs)), 4),
                        "auc_cv_chrono_std": round(float(np.std(aucs)), 4),
                        "auc_train": round(roc_auc_score(y_tr, modeles[nom].predict_proba(X_tr)[:, 1]), 4),
                        "auc_validation": round(roc_auc_score(y_va, probas_va[nom]), 4)})
    cv = pd.DataFrame(cv_rows)
    cv["ecart_train_cv"] = (cv["auc_train"] - cv["auc_cv_chrono_moy"]).round(4)
    cv["ecart_cv_validation"] = (cv["auc_cv_chrono_moy"] - cv["auc_validation"]).round(4)
    cv.to_csv(out / "surapprentissage.csv", index=False)
    print(cv.to_string(index=False))

    sel = res[(res["jeu"] == "val@seuil_P50") & (~res["modele"].str.startswith("naif"))
              & (res["modele"] != "random_forest_profonde")].sort_values("rappel", ascending=False)
    meilleur = sel.iloc[0]["modele"]
    seuil = float(sel.iloc[0]["seuil"])
    print("\nClassement (rappel à précision >= 50 % sur validation) :\n", sel[["modele", "rappel", "precision", "f1", "f2", "roc_auc", "taux_alerte"]].to_string(index=False))
    print(f"==> meilleur provisoire : {meilleur}  seuil={seuil}")

    noms = [n for n in modeles]
    fig, ax = plt.subplots(1, len(noms), figsize=(4 * len(noms), 3.8))
    for a, n in zip(ax, noms):
        s = 0.5
        ConfusionMatrixDisplay.from_predictions(y_va, (probas_va[n] >= s).astype(int), ax=a, colorbar=False,
                                                display_labels=["à l'heure", "retard"])
        a.set_title(f"{n}\n(validation, seuil 0.5)", fontsize=9)
    plt.tight_layout(); plt.savefig(out / "matrices_confusion_validation_seuil05.png", dpi=110); plt.close()

    fig, ax = plt.subplots(1, len(noms), figsize=(4 * len(noms), 3.8))
    for a, n in zip(ax, noms):
        s = res[(res.modele == n) & (res.jeu == "val@seuil_P50")].iloc[0]["seuil"]
        ConfusionMatrixDisplay.from_predictions(y_va, (probas_va[n] >= s).astype(int), ax=a, colorbar=False,
                                                display_labels=["à l'heure", "retard"])
        a.set_title(f"{n}\n(validation, seuil P≥50%={s:.2f})", fontsize=9)
    plt.tight_layout(); plt.savefig(out / "matrices_confusion_validation_seuil_P50.png", dpi=110); plt.close()

    plt.figure(figsize=(5.5, 5))
    for n in noms:
        if n.startswith("naif"):
            continue
        fpr, tpr, _ = roc_curve(y_va, probas_va[n])
        plt.plot(fpr, tpr, label=f"{n} (AUC {roc_auc_score(y_va, probas_va[n]):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=.8); plt.xlabel("Faux positifs"); plt.ylabel("Vrais positifs")
    plt.title("ROC sur la validation (mai 2026)"); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(out / "roc_validation.png", dpi=110); plt.close()

    p = probas_va[meilleur]
    v = va.copy()
    v["proba"] = p
    v["alerte"] = (p >= seuil).astype(int)
    v["duree_creneau_min"] = (v["creneau_fin"] - v["creneau_debut"]).dt.total_seconds() / 60
    v["tranche_charge"] = pd.cut(v["charge_depot_pct"], [0, 55, 63, 70, 79, 100]).astype(str)
    v["heure_demande"] = v["date_demande"].dt.hour
    lignes = []
    for seg in ["depot_id", "meteo_zone", "duree_creneau_min", "tranche_charge", "code_postal"]:
        for modalite, g in v.groupby(seg):
            yv, av = g[TARGET], g["alerte"]
            lignes.append({"segment": seg, "modalite": str(modalite), "n": len(g),
                           "taux_retard_reel": round(yv.mean(), 3), "taux_alerte": round(av.mean(), 3),
                           "rappel": round(recall_score(yv, av, zero_division=0), 3),
                           "precision": round(precision_score(yv, av, zero_division=0), 3),
                           "retards_manques": int(((yv == 1) & (av == 0)).sum())})
    pd.DataFrame(lignes).to_csv(out / "analyse_erreurs_segments.csv", index=False)
    v["type"] = np.select([(v[TARGET] == 1) & (v.alerte == 1), (v[TARGET] == 1) & (v.alerte == 0),
                           (v[TARGET] == 0) & (v.alerte == 1)], ["VP", "FN", "FP"], "VN")
    profil = v.groupby("type")[["proba", "charge_depot_pct", "indice_congestion", "distance_km", "poids_kg",
                                "duree_creneau_min"]].mean().round(2)
    profil["n"] = v["type"].value_counts()
    profil.to_csv(out / "analyse_erreurs_profil.csv")
    print("\nProfil moyen par type de décision :\n", profil)
    calib = {"proba_moyenne_validation": round(float(p.mean()), 4), "taux_retard_reel_validation": round(float(y_va.mean()), 4),
             "proba_moyenne_train": round(float(modeles[meilleur].predict_proba(X_tr)[:, 1].mean()), 4),
             "taux_retard_reel_train": round(float(y_tr.mean()), 4)}
    print("Calibration globale :", calib)

    pipe_best = modeles[meilleur]
    Xf_va = pipe_best.named_steps["features"].transform(X_va)
    aval = Pipeline(pipe_best.steps[1:])
    imp = permutation_importance(aval, Xf_va, y_va, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1)
    imp_df = pd.DataFrame({"variable": Xf_va.columns, "perte_auc": imp.importances_mean.round(4),
                           "ecart_type": imp.importances_std.round(4)}).sort_values("perte_auc", ascending=False)
    imp_df.to_csv(out / "importance_permutation_validation.csv", index=False)
    print(imp_df.to_string(index=False))

    chemin = out / "pipeline_retard.joblib"
    joblib.dump(modeles[meilleur], chemin)
    ref = va.sample(n=200, random_state=SEED).sort_index()
    ref_in = ref[["colis_id"] + REQUEST_COLUMNS].copy()
    for c in ["date_demande", "creneau_debut", "creneau_fin"]:
        ref_in[c] = ref_in[c].dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    ref_in.to_csv(out / "entrees_reference.csv", index=False)
    proba_ref = modeles[meilleur].predict_proba(ref[REQUEST_COLUMNS])[:, 1]
    pd.DataFrame({"colis_id": ref["colis_id"].to_numpy(), "proba_retard": proba_ref}).to_csv(
        out / "predictions_reference_avant_sauvegarde.csv", index=False)
    exemple = ref_in.iloc[0].drop("colis_id").to_dict()
    (out / "exemple_demande.json").write_text(json.dumps(exemple, indent=2, ensure_ascii=False), encoding="utf-8")

    manifeste = {
        "etape": "S1 - pipeline provisoire (test final non utilisé)",
        "donnees": {"fichier": str(DATA.relative_to(DATA.parents[1])), "sha256": sha256_file(DATA),
                    "lignes": len(df), "colonnes": list(df.columns)},
        "decoupage": {"critere": "date_demande (UTC), chronologique, sans mélange",
                      "entrainement": {"debut": str(tr.date_demande.min()), "fin": str(tr.date_demande.max()),
                                       "borne_exclue": str(TRAIN_END), "n": len(tr), "taux_retard": round(float(y_tr.mean()), 4)},
                      "validation": {"debut": str(va.date_demande.min()), "fin": str(va.date_demande.max()),
                                     "borne_exclue": str(VAL_END), "n": len(va), "taux_retard": round(float(y_va.mean()), 4)},
                      "test_final": {"debut": str(te.date_demande.min()), "fin": str(te.date_demande.max()),
                                     "n": len(te), "statut": "non utilisé (réservé à S2)"}},
        "variables_entree": REQUEST_COLUMNS,
        "variables_modele": {"numeriques": NUM, "categorielles": CAT, "heures": HEURES},
        "variables_exclues": {"actual_delivery_at": "inconnue à la demande (fuite de cible)",
                              "is_late": "cible", "colis_id": "identifiant sans valeur prédictive",
                              "mois/semaine": "non extrapolables, la dérive mai-juin serait apprise comme un effet calendaire"},
        "graine": SEED,
        "modele_retenu": meilleur,
        "hyperparametres": {n: hp for n, (_, hp) in candidats().items()},
        "critere_selection": f"rappel maximal sous contrainte de précision >= {PRECISION_MIN} sur la validation (seuil propre à chaque modèle) ; ROC-AUC en garde-fou",
        "seuil_decision": seuil,
        "metriques_validation": res[(res.modele == meilleur) & (res.jeu != "train@0.5")].set_index("jeu").drop(columns="modele").to_dict("index"),
        "reference_tout_en_alerte_validation": arrondir(tout_alerte),
        "calibration_globale": calib,
        "durees_entrainement_s": {k: round(v, 2) for k, v in durees.items()},
        "environnement": {"python": platform.python_version(), "plateforme": platform.platform(),
                          **{lib: version(lib) for lib in ["scikit-learn", "pandas", "numpy", "joblib", "matplotlib"]}},
        "artefacts": {"pipeline": chemin.name, "sha256_pipeline": sha256_file(chemin)},
    }
    (out / "manifeste_reproductibilite.json").write_text(json.dumps(manifeste, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nPipeline sauvegardé : {chemin}")
    return manifeste


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ARTIFACTS))
    main(Path(ap.parse_args().out))
