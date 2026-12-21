# MLOps Pipeline

**[Try the live Streamlit demo](https://mlops-vj.streamlit.app/)**

Train a handwritten digit classifier, record each experiment, and fail CI when a candidate falls below the quality thresholds. The scikit-learn Digits dataset ships with the pinned dependencies, so training runs offline after installation.

## Run locally

From this directory, create a virtual environment with Python 3.14.6.

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then install the dependencies and run the pipeline.

```sh
python -m pip install -r requirements.txt
python train.py train
python train.py runs
```

Try an experiment with stronger regularization using `python train.py train --regularization-c 0.1`. Use `python train.py --runs-dir path/to/runs runs` to list experiments from a different store. Pass the same global option before `train` to write there.

## Streamlit demo

Run `python -m streamlit run streamlit_app.py` after installing `requirements.txt`. The demo trains and caches a model after it passes the same quality gate. Browse handwritten samples or draw your own digit on the canvas, then inspect the prediction and evaluation metrics.

For Streamlit Community Cloud, use branch `main` and entrypoint `streamlit_app.py`. The demo requires no secrets or separate API server. For the trainer and FastAPI alone, install `requirements-service.txt`.

### Drawing feedback and retraining

After predicting a drawing, choose the digit you intended and select **Record answer**. The app reports whether it matched and lets you download corrections as JSON. Feedback stays in the browser session's Streamlit state until exported, with no shared collection service.

Review the image pixels and labels before using a correction. To try a reviewed file locally, run `python train.py train --feedback-file reviewed-corrections.json`. To include approved examples in CI/CD, merge them into `reviewed-feedback.json` and submit the change for review. Training deduplicates repeated drawings, rejects conflicting labels, and excludes images already in the bundled dataset from the feedback set. Corrections are included only in training, and release candidates still have to pass the original holdout gate and prediction smoke test. Only commit examples you have permission to publish.

## Training and quality gate

The candidate fits an RBF support vector classifier on the training partition, with deterministic shear and translation augmentations to help with rough or shifted strokes. A most-frequent-class classifier provides a baseline on the same stratified 25% holdout. The split uses seed 42. Use validation data for tuning before drawing conclusions from the holdout.

| Metric | Minimum |
| --- | ---: |
| Macro F1 | 0.95 |
| Lowest per-class recall | 0.85 |

The command returns exit code 0 when both thresholds pass and exit code 1 when either fails. Try `python train.py train --regularization-c 1e-12` to exercise the failure path. GitHub Actions runs the default candidate and uploads the experiment artifacts even when the gate fails.

## Experiment history

Each completed evaluation gets a unique directory under `runs/`, including failed candidates. `report.json` records the model parameters, environment, dataset and split hashes, augmentation settings, reviewed-feedback count and hash, training script hash, baseline and candidate metrics, and gate result. Confusion matrices follow the label order in the report. `model.joblib` contains the fitted classifier. The two files are published together after both writes complete.

Use the same Python and dependency versions to repeat a run. Compare the dataset and split hashes and evaluation metrics across reports. Run IDs and timestamps differ by design, and serialized models can vary across platforms.

## Model registry and prediction API

The local registry uses the run directory as its backing store. A passing run becomes a registered model version as soon as its report and model are published together. Existing passing runs are available immediately. Failed runs remain in the experiment history. The latest version is determined by the UTC completion timestamp, with the run ID breaking ties.

```sh
python train.py registry
python -m uvicorn api:app
```

Open the [API explorer](http://127.0.0.1:8000/docs) to try the endpoints.

| Endpoint | Behavior |
| --- | --- |
| `GET /model` | Returns the active run ID, timestamp, macro F1, and worst-class recall. |
| `POST /predict` | Accepts `{"pixels": [...]}` and returns the predicted `digit` and model `run_id`. Send exactly 64 integers from 0 through 16 in row-major order for an 8×8 image. |

The API checks for a newer passing run on each request and caches the loaded model per process. A new passing model takes effect without a restart. Both endpoints return HTTP 503 when there is no passing model or the active artifact cannot be loaded. Invalid prediction input returns HTTP 422.

Set `MLOPS_RUNS_DIR` before starting Uvicorn if training uses a custom `--runs-dir`. The API and training process must share access to that directory. Give the API read access to trusted artifacts created by the training pipeline because loading Joblib files executes serialized Python code.

To test the full promotion and serving flow locally, install `requirements-dev.txt` and run `python -m unittest -v`. CI runs the same tests.

## Run with Docker Compose

With Docker running, use these commands from this directory.

```sh
docker compose run --rm --build train
docker compose up -d --wait api
```

Open the [containerized API explorer](http://127.0.0.1:8001/docs). Compose publishes the API on port 8001 by default so it can run alongside the local server on port 8000. Set `MLOPS_PORT` to choose another host port.

The one-shot trainer writes to the `model_registry` named volume. The API mounts the same volume read-only and checks `/model` for readiness. The volume starts empty and persists across container removal and `docker compose down`. Local `runs/` artifacts stay on the host.

Run another candidate while the API is up with `docker compose run --rm train --regularization-c 0.1`. A failed training run exits with code 1 and the API continues serving the previous passing model.

## GitHub Actions and GHCR

The [MLOps CI/CD workflow](.github/workflows/mlops-quality.yml) runs on pushes, pull requests, and manual dispatches. It runs the Python tests, builds the Docker image, trains inside Compose on a fresh registry volume, and verifies that `/predict` returns digit 0 and the run ID from that training report. The Actions run retains the training reports for inspection.

Successful pushes to the repository's default branch publish the same tested image as `ghcr.io/<owner>/mlops-pipeline:<full-commit-sha>`, with the owner name lowercased. Pull requests and manual dispatches run verification only. The publish job authenticates with the repository's built-in GitHub Actions token.

The published image contains the trainer and API. Run training against the deployment's model registry volume before serving predictions.

## Staging deployment

After publication, the staging job runs on a fresh GitHub-hosted runner. It pulls the private GHCR image by digest, trains it in Compose, and checks that both `/model` and `/predict` report the passing run ID. The job removes its temporary containers and volume when it finishes.

To run a persistent staging instance on a Linux Docker host, authenticate Docker to GHCR with an account that can pull the package. From the repository root, substitute the full image reference from the staging job summary.

```sh
export COMPOSE_PROJECT_NAME=mlops-staging
export MLOPS_PORT=8002
export MLOPS_IMAGE='ghcr.io/<owner>/mlops-pipeline@sha256:<digest>'

docker pull "$MLOPS_IMAGE"
docker compose run --rm -T --pull never train > container-training.json &&
  docker compose up -d --no-build --pull never --wait api &&
  python3 smoke_predict.py container-training.json --base-url http://127.0.0.1:8002
```

The staging project has its own model registry volume. Use `docker compose down` to stop it while preserving the saved runs.

## Sample prediction

Paste this into `POST /predict` in the API explorer. The default model predicts **0**.

```json
{
  "pixels": [
    0, 0, 5, 13, 9, 1, 0, 0,
    0, 0, 13, 15, 10, 15, 5, 0,
    0, 3, 15, 2, 0, 11, 8, 0,
    0, 4, 12, 0, 0, 8, 8, 0,
    0, 5, 8, 0, 0, 9, 8, 0,
    0, 4, 11, 0, 1, 12, 7, 0,
    0, 2, 14, 5, 10, 12, 0, 0,
    0, 0, 6, 13, 10, 0, 0, 0
  ]
}
```
