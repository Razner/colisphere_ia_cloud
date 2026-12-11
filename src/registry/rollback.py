"""M03 B : simule une régression, puis revient au champion d'origine."""
import json

import mlflow
import numpy as np
from mlflow import MlflowClient

from src.registry.outils import SORTIE, charger_modele, donnees_validation, proba_retard

uri = "http://127.0.0.1:5000"
mlflow.set_tracking_uri(uri)
client = MlflowClient(tracking_uri=uri)
name = "Colisphere-Retard"


def champion() -> str:
    return client.get_model_version_by_alias(name, "champion").version


if __name__ == "__main__":
    X, y, _ = donnees_validation()
    X = X.iloc[:200]

    # 1. Champion actuel chargé en mémoire + prédiction de référence
    old = client.get_model_version_by_alias(name, "champion")
    modele_ancien = charger_modele(f"models:/{name}@champion")
    ref = proba_retard(modele_ancien, X)
    print(f"AVANT      : champion = version {old.version}")

    # 2. previous = version actuelle ; une autre version simule la régression
    client.set_registered_model_alias(name, "previous", old.version)
    autres = [v.version for v in client.search_model_versions(f"name='{name}'")
              if v.version != old.version]
    demo_version = sorted(autres, key=int)[-1]

    journal = {"avant": old.version, "demo": demo_version}
    try:
        # 3. On déplace champion vers la version "régressée"
        client.set_registered_model_alias(name, "champion", demo_version)
        pendant = champion()
        modele_nouveau = charger_modele(f"models:/{name}@champion")
        p_nouveau = proba_retard(modele_nouveau, X)
        p_ancien_encore = proba_retard(modele_ancien, X)  # objet resté en mémoire
        print(f"PENDANT    : champion = version {pendant}")
        print("  ancien objet en mémoire = référence ?      ", bool(np.allclose(p_ancien_encore, ref, atol=1e-12, rtol=0)))
        print("  modèle rechargé = référence ?              ", bool(np.allclose(p_nouveau, ref, atol=1e-12, rtol=0)))
        print(f"  écart max des probabilités après rechargement : {np.abs(p_nouveau - ref).max():.4f}")
        journal.update({
            "pendant": pendant,
            "ancien_objet_inchange": bool(np.allclose(p_ancien_encore, ref, atol=1e-12, rtol=0)),
            "recharge_different": bool(not np.allclose(p_nouveau, ref, atol=1e-12, rtol=0)),
            "ecart_max_apres_rechargement": float(np.abs(p_nouveau - ref).max()),
            "exemple_proba_avant": [round(float(p), 6) for p in ref[:3]],
            "exemple_proba_pendant": [round(float(p), 6) for p in p_nouveau[:3]],
        })
    finally:
        # 4. Toujours restaurer, même si une erreur arrive plus haut
        client.set_registered_model_alias(name, "champion", old.version)

    # 5. Vérification après restauration
    apres = champion()
    p_apres = proba_retard(charger_modele(f"models:/{name}@champion"), X)
    identique = bool(np.allclose(p_apres, ref, atol=1e-12, rtol=0))
    print(f"APRÈS      : champion = version {apres}")
    print("  prédictions = référence ?                  ", identique)
    journal.update({"apres": apres, "predictions_restaurees": identique,
                    "exemple_proba_apres": [round(float(p), 6) for p in p_apres[:3]]})
    assert apres == old.version and identique
    (SORTIE / "rollback.json").write_text(json.dumps(journal, indent=2), encoding="utf-8")
