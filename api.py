import logging
import os
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, HTTPException
from joblib import load
from pydantic import BaseModel, Field

from registry import DEFAULT_RUNS, registered_models


logger = logging.getLogger(__name__)
Pixel = Annotated[int, Field(strict=True, ge=0, le=16)]


class PredictionRequest(BaseModel):
    pixels: list[Pixel] = Field(min_length=64, max_length=64)


class ModelVersion(BaseModel):
    run_id: str
    created_at: str
    macro_f1: float
    worst_class_recall: float


class Prediction(BaseModel):
    digit: int
    run_id: str


def create_app(runs_dir: Path) -> FastAPI:
    app = FastAPI(title="Digit Classifier")
    model_lock = Lock()
    cached_run_id = None
    cached_model = None

    def active_model():
        nonlocal cached_run_id, cached_model
        with model_lock:
            try:
                report = next(registered_models(runs_dir), None)
                if report is not None:
                    run_id = report["run_id"]
                    artifact = runs_dir / run_id / "model.joblib"
                    if not artifact.is_file():
                        raise FileNotFoundError(artifact)
                    if cached_run_id != run_id:
                        cached_model = load(artifact)
                        cached_run_id = run_id
                    return report, cached_model
            except Exception as error:
                logger.exception("Could not load the active model from the registry")
                raise HTTPException(503, "The model registry or active artifact is unavailable") from error
        raise HTTPException(503, "No model has passed the quality gate")

    @app.get("/model", response_model=ModelVersion)
    def model_version():
        report, _ = active_model()
        return ModelVersion(
            run_id=report["run_id"],
            created_at=report["created_at"],
            macro_f1=report["metrics"]["macro_f1"],
            worst_class_recall=report["metrics"]["worst_class_recall"],
        )

    @app.post("/predict", response_model=Prediction)
    def predict(request: PredictionRequest):
        report, model = active_model()
        return Prediction(digit=int(model.predict([request.pixels])[0]), run_id=report["run_id"])

    return app


app = create_app(Path(os.environ.get("MLOPS_RUNS_DIR", DEFAULT_RUNS)))
