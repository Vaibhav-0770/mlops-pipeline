from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from httpx import ASGITransport, AsyncClient
from sklearn.datasets import load_digits

from api import create_app
from registry import registered_models
from train import train


class ModelServingTest(unittest.IsolatedAsyncioTestCase):
    async def test_running_api_serves_only_the_latest_passing_candidate(self):
        with TemporaryDirectory() as directory:
            runs_dir = Path(directory)
            features, labels = load_digits(return_X_y=True)
            sample = {"pixels": features[0].astype(int).tolist()}
            transport = ASGITransport(app=create_app(runs_dir))
            async with AsyncClient(transport=transport, base_url="http://testserver") as client:
                response = await client.post("/predict", json=sample)
                self.assertEqual(response.status_code, 503)

                first = train(runs_dir, 1.0)
                self.assertTrue(first["gate"]["passed"])
                response = await client.post("/predict", json=sample)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json(), {"digit": int(labels[0]), "run_id": first["run_id"]})

                rejected = train(runs_dir, 1e-12)
                self.assertFalse(rejected["gate"]["passed"])
                response = await client.get("/model")
                self.assertEqual(response.json()["run_id"], first["run_id"])

                latest = train(runs_dir, 1.0)
                self.assertTrue(latest["gate"]["passed"])
                self.assertEqual(
                    [report["run_id"] for report in registered_models(runs_dir)],
                    [latest["run_id"], first["run_id"]],
                )
                response = await client.get("/model")
                self.assertEqual(response.json()["run_id"], latest["run_id"])
                response = await client.post("/predict", json=sample)
                self.assertEqual(response.json()["run_id"], latest["run_id"])

    async def test_prediction_validates_image_shape_and_pixel_values(self):
        with TemporaryDirectory() as directory:
            transport = ASGITransport(app=create_app(Path(directory)))
            async with AsyncClient(transport=transport, base_url="http://testserver") as client:
                for pixels in ([0] * 63, [0] * 65, [0] * 63 + [-1], [0] * 63 + [17], [0] * 63 + ["1"]):
                    with self.subTest(length=len(pixels), last_pixel=pixels[-1]):
                        response = await client.post("/predict", json={"pixels": pixels})
                        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
