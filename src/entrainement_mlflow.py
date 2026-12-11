from __future__ import annotations
import json
import os
import platform
import sys
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from colisphere_features import (
    ARTIFACTS,
    DATA,
    REQUEST_COLUMNS,
    SEED,
    TARGET,
    TRAIN_END,
    VAL_END,
    FeatureBuilder,
    charger_demandes,
    decouper_chronologiquement,
    sha256_file,
)

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

EXPERIMENT_NAME = "Colisphère"

OUT = ARTIFACTS / "mlflow"

PRECISION_MIN = 0.50
BETA = 2

CAT = [
    "depot_id",
    "code_postal",
    "meteo_zone"
]

NUM = [
    "poids_kg",
    "distance_km",
    "indice_congestion",
    "charge_depot_pct",
    "duree_creneau_min",
    "delai_avant_creneau_h",
]

HEURES = [
    "heure_demande",
    "heure_creneau_debut",
    "heure_creneau_fin"
]

def prep_lineaire():

    return ColumnTransformer([
        (
            "num",
            StandardScaler(),
            NUM
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            CAT + HEURES
        )
    ])


def prep_arbres():

    return ColumnTransformer([
        (
            "num",
            "passthrough",
            NUM + HEURES
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            CAT
        )
    ])

def construire_pipeline(famille, params):

    if famille == "logistic_regression":

        model = LogisticRegression(
            C=params["C"],
            max_iter=1500,
            solver="lbfgs",
            random_state=SEED
        )

        prep = prep_lineaire()

    elif famille == "random_forest":

        model = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features="sqrt",
            n_jobs=1,
            random_state=SEED
        )

        prep = prep_arbres()

    elif famille == "hist_gradient_boosting":

        model = HistGradientBoostingClassifier(
            learning_rate=params["learning_rate"],
            max_iter=params["max_iter"],
            max_leaf_nodes=15,
            min_samples_leaf=50,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=SEED
        )

        prep = prep_arbres()

    else:
        raise ValueError("Famille inconnue")

    return Pipeline([
        ("features", FeatureBuilder()),
        ("prep", prep),
        ("model", model)
    ])

CONFIGURATIONS = [

    {
        "run_name": "logreg_C_0.1",
        "famille": "logistic_regression",
        "params": {"C": 0.1}
    },

    {
        "run_name": "logreg_C_1",
        "famille": "logistic_regression",
        "params": {"C": 1.0}
    },

    {
        "run_name": "logreg_C_10",
        "famille": "logistic_regression",
        "params": {"C": 10.0}
    },

    {
        "run_name": "rf_150",
        "famille": "random_forest",
        "params": {
            "n_estimators": 150,
            "max_depth": 12,
            "min_samples_leaf": 20
        }
    },

    {
        "run_name": "rf_300",
        "famille": "random_forest",
        "params": {
            "n_estimators": 300,
            "max_depth": 12,
            "min_samples_leaf": 20
        }
    },

    {
        "run_name": "rf_300_leaf10",
        "famille": "random_forest",
        "params": {
            "n_estimators": 300,
            "max_depth": 12,
            "min_samples_leaf": 10
        }
    },

    {
        "run_name": "hgb_100",
        "famille": "hist_gradient_boosting",
        "params": {
            "learning_rate": 0.05,
            "max_iter": 100
        }
    },

    {
        "run_name": "hgb_200",
        "famille": "hist_gradient_boosting",
        "params": {
            "learning_rate": 0.05,
            "max_iter": 200
        }
    },

    {
        "run_name": "hgb_150_lr008",
        "famille": "hist_gradient_boosting",
        "params": {
            "learning_rate": 0.08,
            "max_iter": 150
        }
    }
]

def choisir_seuil(y_true, proba):

    seuils = np.unique(
        np.quantile(
            proba,
            np.linspace(0.01, 0.99, 197)
        )
    )

    candidats = []

    for seuil in seuils:

        pred = (proba >= seuil).astype(int)

        precision = precision_score(
            y_true,
            pred,
            zero_division=0
        )

        rappel = recall_score(
            y_true,
            pred,
            zero_division=0
        )

        if precision >= PRECISION_MIN:

            f2 = fbeta_score(
                y_true,
                pred,
                beta=BETA,
                zero_division=0
            )

            candidats.append(
                (rappel, f2, float(seuil))
            )

    if not candidats:
        raise RuntimeError(
            "Aucun seuil ne respecte la précision minimale."
        )

    return max(candidats)[2]

def calculer_metriques(y_true, proba, seuil):

    pred = (proba >= seuil).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        pred,
        labels=[0, 1]
    ).ravel()

    return {

        "accuracy": float(
            accuracy_score(y_true, pred)
        ),

        "precision": float(
            precision_score(
                y_true, pred, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true, pred, zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true, pred, zero_division=0
            )
        ),

        "f2": float(
            fbeta_score(
                y_true, pred,
                beta=2,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_true, proba)
        ),

        "pr_auc": float(
            average_precision_score(y_true, proba)
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "retards_manques": int(fn),
        "fausses_alertes": int(fp)
    }

def sauver_matrice(y_true, proba, seuil, chemin):

    pred = (proba >= seuil).astype(int)

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        pred,
        labels=[0, 1],
        display_labels=[
            "A l'heure",
            "En retard"
        ],
        cmap="Blues",
        colorbar=False,
        ax=ax
    )

    ax.set_title("Matrice de confusion - Validation")

    fig.tight_layout()

    fig.savefig(chemin, dpi=130)

    plt.close(fig)


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_experiment(EXPERIMENT_NAME)

    df = charger_demandes()

    train, validation, test = decouper_chronologiquement(df)

    X_train = train[REQUEST_COLUMNS]
    y_train = train[TARGET].to_numpy()

    X_val = validation[REQUEST_COLUMNS]
    y_val = validation[TARGET].to_numpy()

    X_test = test[REQUEST_COLUMNS]
    y_test = test[TARGET].to_numpy()

    data_hash = sha256_file(DATA)

    print("================================")
    print("DEMARRAGE MLFLOW")
    print("================================")

    print("Expérience :", EXPERIMENT_NAME)

    print("Train :", len(train))
    print("Validation :", len(validation))
    print("Test :", len(test))

    print("SHA256 :", data_hash)

    runs = []

    for config in CONFIGURATIONS:

        print("\nEntraînement :", config["run_name"])

        pipe = construire_pipeline(
            config["famille"],
            config["params"]
        )

        with mlflow.start_run(
            run_name=config["run_name"]
        ) as run:

            mlflow.set_tags({

                "famille": config["famille"],

                "selection": "validation",

                "version_donnees": data_hash,

                "validation": "mai_2026"

            })

            mlflow.log_params(config["params"])

            mlflow.log_params({

                "seed": SEED,

                "precision_min": PRECISION_MIN,

                "n_train": len(train),

                "n_validation": len(validation),

                "n_test_reserve": len(test),

                "python": platform.python_version(),

                "sklearn": sklearn.__version__

            })

            debut = time.perf_counter()

            pipe.fit(X_train, y_train)

            temps = time.perf_counter() - debut

            proba_train = pipe.predict_proba(X_train)[:, 1]

            proba_val = pipe.predict_proba(X_val)[:, 1]

            seuil = choisir_seuil(y_val, proba_val)

            metriques_train = calculer_metriques(
                y_train,
                proba_train,
                0.5
            )

            metriques_val = calculer_metriques(
                y_val,
                proba_val,
                seuil
            )

            mlflow.log_metric("temps_entrainement", temps)

            mlflow.log_metric("seuil_decision", seuil)

            mlflow.log_metrics({
                "train_" + k: v
                for k, v in metriques_train.items()
            })

            mlflow.log_metrics({
                "validation_" + k: v
                for k, v in metriques_val.items()
            })

            run_dir = OUT / "runs" / config["run_name"]

            run_dir.mkdir(parents=True, exist_ok=True)

            cm_path = run_dir / "matrice_confusion.png"

            sauver_matrice(
                y_val,
                proba_val,
                seuil,
                cm_path
            )

            mlflow.log_artifact(
                str(cm_path),
                artifact_path="evaluation"
            )

            mlflow.log_dict(
                config,
                "configuration.json"
            )

            mlflow.log_dict({

                "sha256": data_hash,

                "train": len(train),

                "validation": len(validation),

                "test": len(test),

                "train_end": str(TRAIN_END),

                "validation_end": str(VAL_END)

            }, "decoupage.json")

            exemple = X_train.head(5).copy()

            for col in [
                "date_demande",
                "creneau_debut",
                "creneau_fin"
            ]:
                exemple[col] = pd.to_datetime(
                    exemple[col],
                    utc=True
                ).dt.tz_localize(None)

            prediction_exemple = pipe.predict(exemple)

            signature = infer_signature(
                exemple,
                prediction_exemple
            )

            mlflow.sklearn.log_model(
                sk_model=pipe,
                name="model",
                signature=signature,
                input_example=exemple,
                skops_trusted_types=[
                    "colisphere_features.FeatureBuilder",
                    "sklearn.tree._tree.Tree",
                    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
                ]
            )

            record = {

                "run_id": run.info.run_id,

                "run_name": config["run_name"],

                "famille": config["famille"],

                "temps": temps,

                "seuil": seuil,

                **metriques_val

            }

            runs.append(record)

            print(
                f"Rappel={metriques_val['recall']:.3f} | "
                f"Précision={metriques_val['precision']:.3f} | "
                f"F2={metriques_val['f2']:.3f} | "
                f"FN={metriques_val['fn']} | "
                f"FP={metriques_val['fp']}"
            )

    classement = sorted(
        runs,
        key=lambda r: (
            r["recall"],
            r["f2"],
            r["roc_auc"],
            -r["temps"]
        ),
        reverse=True
    )

    meilleur = classement[0]

    run_id = meilleur["run_id"]

    model_uri = f"runs:/{run_id}/model"

    print("\n================================")
    print("MEILLEUR MODELE")
    print("================================")

    print("Nom :", meilleur["run_name"])

    print("Run ID :", run_id)

    print("URI :", model_uri)

    print("Seuil :", meilleur["seuil"])

    pd.DataFrame(classement).to_csv(
        OUT / "comparaison_runs.csv",
        index=False
    )

    selection = {

        "run_id": run_id,

        "run_name": meilleur["run_name"],

        "model_uri": model_uri,

        "seuil_decision": meilleur["seuil"],

        "critere": (
            "Rappel maximal avec précision >= 0.50, "
            "puis F2, ROC-AUC et temps."
        ),

        "test_evalue": False

    }

    (OUT / "selection.json").write_text(
        json.dumps(
            selection,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nEvaluation finale sur le test...")

    final_model = mlflow.sklearn.load_model(model_uri)

    proba_test = final_model.predict_proba(X_test)[:, 1]

    metriques_test = calculer_metriques(
        y_test,
        proba_test,
        meilleur["seuil"]
    )

    cm_test = OUT / "matrice_confusion_test.png"

    sauver_matrice(
        y_test,
        proba_test,
        meilleur["seuil"],
        cm_test
    )

    with mlflow.start_run(run_id=run_id):

        mlflow.log_metrics({
            "test_final_" + k: v
            for k, v in metriques_test.items()
        })

        mlflow.log_artifact(
            str(cm_test),
            artifact_path="test_final"
        )

        mlflow.set_tag(
            "modele_final",
            "true"
        )

        mlflow.set_tag(
            "test_evalue_une_fois",
            "true"
        )

    selection["test_evalue"] = True

    selection["metriques_test"] = metriques_test

    (OUT / "selection.json").write_text(
        json.dumps(
            selection,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nRESULTATS TEST FINAL")

    print(
        json.dumps(
            metriques_test,
            indent=4,
            ensure_ascii=False
        )
    )

    ref = validation.sample(
        n=min(200, len(validation)),
        random_state=SEED
    ).sort_index()

    ref_input = ref[REQUEST_COLUMNS].copy()

    for col in [
        "date_demande",
        "creneau_debut",
        "creneau_fin"
    ]:
        ref_input[col] = pd.to_datetime(
            ref_input[col],
            utc=True
        ).astype(str)

    ref_input.insert(
        0,
        "colis_id",
        ref["colis_id"].to_numpy()
    )

    ref_input.to_csv(
        OUT / "entrees_reference_validation.csv",
        index=False
    )

    ref_proba = final_model.predict_proba(
        ref[REQUEST_COLUMNS]
    )[:, 1]

    pd.DataFrame({
        "proba_retard": ref_proba,
        "alerte": (
            ref_proba >= meilleur["seuil"]
        ).astype(int)
    }).to_csv(
        OUT / "predictions_reference_validation.csv",
        index=False
    )

    print("\nS2 ENTRAINEMENT TERMINE")


if __name__ == "__main__":
    main()