import os
import logging
import mlflow
import mlflow.sklearn

from contextlib import asynccontextmanager
from mlflow import MlflowClient
from fastapi import FastAPI, HTTPException, Request

from src.api.schemas import Demande, Lot
from src.api.inference import calculer_predictions

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

URI = os.environ["MLFLOW_TRACKING_URI"]
NAME = os.environ["MODEL_NAME"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(URI)
    client = MlflowClient(tracking_uri=URI)

    v = client.get_model_version_by_alias(NAME, "champion")
    model_uri = f"models:/{NAME}/{v.version}"

    app.state.model = mlflow.sklearn.load_model(model_uri)
    app.state.version = v.version

    run = client.get_run(v.run_id)

    app.state.run_id = v.run_id
    app.state.alias = "champion"
    app.state.threshold = float(
        run.data.params.get("threshold", 0.5)
    )

    logger.info("Modèle %s version %s chargé", NAME, v.version)

    yield


app = FastAPI(
    title="Colisphère - API de prédiction",
    lifespan=lifespan
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model/info")
def model_info():
    return {
        "model_name": NAME,
        "version": app.state.version,
        "run_id": app.state.run_id,
        "alias": app.state.alias,
        "threshold": app.state.threshold
    }


@app.post("/predict")
def predict(demande: Demande, request: Request):
    try:
        resultats = calculer_predictions(
            request.app.state.model,
            [demande.model_dump()],
            request.app.state.threshold
        )
        return resultats[0]

    except Exception as exc:
        logger.exception("Erreur pendant la prédiction")
        raise HTTPException(
            status_code=500,
            detail="Erreur interne pendant la prédiction."
        ) from exc


@app.post("/predict/batch")
def predict_batch(lot: Lot, request: Request):
    try:
        resultats = calculer_predictions(
            request.app.state.model,
            [observation.model_dump() for observation in lot.observations],
            request.app.state.threshold
        )
        return {"predictions": resultats}

    except Exception as exc:
        logger.exception("Erreur pendant les prédictions groupées")
        raise HTTPException(
            status_code=500,
            detail="Erreur interne pendant les prédictions groupées."
        ) from exc