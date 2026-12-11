"""M02 C : description, tags et alias des versions."""
import mlflow
from mlflow import MlflowClient

from src.registry.outils import CANDIDATS, PERIODE_VALIDATION, empreinte_donnees, seuil_du_run

uri = "http://127.0.0.1:5000"
mlflow.set_tracking_uri(uri)
client = MlflowClient(tracking_uri=uri)
name = "Colisphere-Retard"

DESCRIPTION_MODELE = (
    "Prédit la probabilité qu'un colis soit livré après la fin de son créneau, "
    "à partir des informations connues à la création de la demande. "
    "Une alerte est levée quand la probabilité atteint le seuil du modèle."
)


def documenter(version: str, meta: dict):
    """Ajoute une description et les tags d'une version."""
    client.update_model_version(name, version, description=meta["description"])
    for cle in ("famille", "provenance", "seuil", "periode_validation"):
        client.set_model_version_tag(name, version, cle, str(meta[cle]))


if __name__ == "__main__":
    client.update_registered_model(name, description=DESCRIPTION_MODELE)
    donnees = empreinte_donnees()
    versions = sorted(client.search_model_versions(f"name='{name}'"),
                      key=lambda v: int(v.version))
    for v, cand in zip(versions, CANDIDATS):
        seuil = seuil_du_run(client, v.run_id)
        documenter(v.version, {
            "description": (f"{cand['run_name']} ({cand['famille']}). "
                            f"Seuil d'alerte {seuil:.4f}, choisi sur la validation de mai."),
            "famille": cand["famille"],
            "provenance": f"run {v.run_id} / données sha256 {donnees[:12]}",
            "seuil": f"{seuil:.6f}",
            "periode_validation": PERIODE_VALIDATION,
        })
        print("version", v.version, "documentée :", cand["run_name"])

    # Provisoire : le champion est la version 1, le challenger la version 2.
    client.set_registered_model_alias(name, "champion", "1")
    client.set_registered_model_alias(name, "challenger", "2")
    print("alias :", client.get_registered_model(name).aliases)
