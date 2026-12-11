"""M02 B : liste les versions, runs sources, statuts, paramètres et métriques."""
import mlflow
from mlflow import MlflowClient

uri = "http://127.0.0.1:5000"
mlflow.set_tracking_uri(uri)
client = MlflowClient(tracking_uri=uri)
name = "Colisphere-Retard"

METRIQUES = ["seuil_decision", "validation_recall", "validation_precision",
             "validation_f2", "validation_roc_auc"]


def lister():
    versions = sorted(client.search_model_versions(f"name='{name}'"),
                      key=lambda v: int(v.version))
    for v in versions:
        run = client.get_run(v.run_id)
        print("-" * 60)
        print("version", v.version, "| run", v.run_id, "| statut", v.status)
        print("run_name   :", run.info.run_name)
        print("source     :", v.source)
        print("params     :", run.data.params)
        print("métriques  :", {k: round(run.data.metrics[k], 4)
                               for k in METRIQUES if k in run.data.metrics})
        print("tags       :", v.tags)
    print("-" * 60)
    print("alias :", client.get_registered_model(name).aliases)
    return versions


if __name__ == "__main__":
    lister()
