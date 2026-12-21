import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


SAMPLE_PIXELS = [
    0, 0, 5, 13, 9, 1, 0, 0,
    0, 0, 13, 15, 10, 15, 5, 0,
    0, 3, 15, 2, 0, 11, 8, 0,
    0, 4, 12, 0, 0, 8, 8, 0,
    0, 5, 8, 0, 0, 9, 8, 0,
    0, 4, 11, 0, 1, 12, 7, 0,
    0, 2, 14, 5, 10, 12, 0, 0,
    0, 0, 6, 13, 10, 0, 0, 0,
]


def main():
    parser = argparse.ArgumentParser(description="Verify the API serves the newly trained model.")
    parser.add_argument("report", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report["gate"]["passed"] is not True:
        raise SystemExit("The candidate in the training report did not pass the quality gate.")

    base_url = args.base_url.rstrip("/")
    with urlopen(f"{base_url}/model", timeout=10) as response:
        active_model = json.load(response)
    if active_model["run_id"] != report["run_id"]:
        raise SystemExit(f"Unexpected active model: {active_model['run_id']}")

    request = Request(
        f"{base_url}/predict",
        data=json.dumps({"pixels": SAMPLE_PIXELS}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=10) as response:
        result = json.load(response)
        if response.status != 200:
            raise SystemExit(f"Expected HTTP 200, got {response.status}.")

    expected = {"digit": 0, "run_id": report["run_id"]}
    if result != expected or type(result["digit"]) is not int:
        raise SystemExit(f"Expected {expected!r}, got {result!r}.")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
