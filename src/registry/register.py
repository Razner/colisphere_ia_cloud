"""M02 B : enregistre les trois candidats sous le nom Colisphere-Retard."""
import mlflow
from mlflow import MlflowClient

from src.registry.outils import candidats

uri = "http://127.0.0.1:5000"
mlflow.set_tracking_uri(uri)
client = MlflowClient(tracking_uri=uri)
name = "Colisphere-Retard"


def deja_enregistre(model_id: str):
    """Renvoie la version qui vient déjà de ce Model ID, sinon None."""
    try:
        versions = client.search_model_versions(f"name='{name}'")
    except Exception:
        return None
    for v in versions:
        if v.source == f"models:/{model_id}" or getattr(v, "model_id", None) == model_id:
            return v
    return None


def enregistrer(model_id: str):
    v = deja_enregistre(model_id)
    if v is not None:
        print(f"{model_id} est déjà la version {v.version}, rien à faire.")
        return v
    v = mlflow.register_model(f"models:/{model_id}", name)
    print(f"{model_id} enregistré : version {v.version}")
    return v


if __name__ == "__main__":
    for c in candidats():
        print(c["run_name"], c["run_id"], c["model_id"])
        enregistrer(c["model_id"])
