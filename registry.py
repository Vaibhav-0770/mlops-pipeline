import json
from pathlib import Path


DEFAULT_RUNS = Path(__file__).resolve().parent / "runs"


def list_runs(runs_dir):
    reports = []
    for path in runs_dir.glob("*/report.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["run_id"] != path.parent.name:
            raise ValueError(f"Run ID does not match its directory: {path}")
        reports.append(report)
    return sorted(reports, key=lambda report: (report["created_at"], report["run_id"]), reverse=True)


def registered_models(runs_dir):
    return (report for report in list_runs(runs_dir) if report["gate"]["passed"] is True)
