import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from uuid import uuid4
from datetime import datetime, timezone

from joblib import dump
import numpy as np
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from registry import DEFAULT_RUNS, list_runs, registered_models


SPLIT_SEED = 42
TEST_FRACTION = 0.25
MINIMUMS = {"macro_f1": 0.95, "worst_class_recall": 0.85}


def digest(*arrays):
    checksum = hashlib.sha256()
    for array in arrays:
        canonical = np.ascontiguousarray(array, dtype="<i8")
        checksum.update(json.dumps(canonical.shape).encode("ascii"))
        checksum.update(canonical.tobytes())
    return checksum.hexdigest()


def evaluate(truth, predictions, labels):
    recall = recall_score(truth, predictions, labels=labels, average=None)
    return {
        "macro_f1": float(f1_score(truth, predictions, labels=labels, average="macro")),
        "worst_class_recall": float(recall.min()),
        "recall_by_class": dict(zip(map(str, labels), recall.tolist())),
        "confusion_matrix": confusion_matrix(truth, predictions, labels=labels).tolist(),
    }


def train(runs_dir, regularization):
    features, targets = load_digits(return_X_y=True)
    labels = np.unique(targets)
    train_rows, test_rows = train_test_split(
        np.arange(len(targets)),
        test_size=TEST_FRACTION,
        stratify=targets,
        random_state=SPLIT_SEED,
    )
    parameters = {"C": regularization, "solver": "lbfgs", "max_iter": 1000}
    model = make_pipeline(StandardScaler(), LogisticRegression(**parameters))
    baseline = DummyClassifier(strategy="most_frequent")
    with threadpool_limits(limits=1):
        model.fit(features[train_rows], targets[train_rows])
        baseline.fit(features[train_rows], targets[train_rows])
        predictions = model.predict(features[test_rows])
        baseline_predictions = baseline.predict(features[test_rows])

    metrics = evaluate(targets[test_rows], predictions, labels)
    failures = [metric for metric, minimum in MINIMUMS.items() if metrics[metric] < minimum]
    report = {
        "run_id": uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": "StandardScaler + LogisticRegression",
        "parameters": parameters,
        "dataset": {
            "name": "sklearn.datasets.load_digits",
            "sha256": digest(features, targets),
            "labels": labels.tolist(),
        },
        "split": {
            "seed": SPLIT_SEED,
            "test_fraction": TEST_FRACTION,
            "train_count": len(train_rows),
            "test_count": len(test_rows),
            "sha256": digest(train_rows, test_rows),
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": {
            name: version(name)
            for name in ("scikit-learn", "numpy", "scipy", "joblib", "threadpoolctl")
        },
        "training_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "metrics": metrics,
        "baseline": {
            "model": "DummyClassifier(most_frequent)",
            "metrics": evaluate(targets[test_rows], baseline_predictions, labels),
        },
        "gate": {"passed": not failures, "minimums": MINIMUMS, "failed_metrics": failures},
    }

    runs_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".staging-", dir=runs_dir) as temporary_dir:
        staged = Path(temporary_dir) / "run"
        staged.mkdir()
        dump(model, staged / "model.joblib", compress=3)
        (staged / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged.rename(runs_dir / report["run_id"])
    return report


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a handwritten digit classifier.")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train a candidate and apply the quality gate.")
    training.add_argument("--regularization-c", type=float, default=1.0)
    commands.add_parser("runs", help="List completed experiments.")
    commands.add_parser("registry", help="List passing model versions, newest first.")
    args = parser.parse_args()

    if args.command in {"runs", "registry"}:
        reports = (
            list_runs(args.runs_dir) if args.command == "runs" else registered_models(args.runs_dir)
        )
        for report in reports:
            status = "PASS" if report["gate"]["passed"] else "FAIL"
            print(
                f"{report['created_at']}  {report['run_id']}  {status}"
                f"  C={report['parameters']['C']:g}"
                f"  macro F1={report['metrics']['macro_f1']:.4f}"
                f"  worst recall={report['metrics']['worst_class_recall']:.4f}"
            )
        return 0

    if not np.isfinite(args.regularization_c) or args.regularization_c <= 0:
        parser.error("--regularization-c must be finite and greater than zero")
    report = train(args.runs_dir, args.regularization_c)
    print(json.dumps(report, indent=2))
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
