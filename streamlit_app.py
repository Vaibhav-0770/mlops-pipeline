from pathlib import Path
from tempfile import TemporaryDirectory

from joblib import load
import numpy as np
from sklearn.datasets import load_digits
import streamlit as st

from train import train


@st.cache_resource
def demo_model():
    with TemporaryDirectory() as directory:
        runs = Path(directory)
        report = train(runs, 1.0)
        if not report["gate"]["passed"]:
            return None, report
        return load(runs / report["run_id"] / "model.joblib"), report


st.set_page_config(page_title="MLOps Pipeline · Digit Classifier")
st.title("Handwritten digit classifier")
st.write("Choose a handwritten sample and see how the model classifies it.")

with st.spinner("Training and checking the demo model…"):
    model, report = demo_model()
if model is None:
    st.error("The demo model did not pass the quality gate.")
    st.stop()

digits = load_digits()
digit = st.selectbox("Sample digit", options=list(range(10)))
samples = np.flatnonzero(digits.target == digit)
sample = st.slider("Example", min_value=1, max_value=len(samples), value=1)
row = samples[sample - 1]

left, right = st.columns(2)
pixels = (digits.data[row] * (255 / 16)).astype(np.uint8)
cells = "".join(
    f'<span style="background-color: rgb({pixel}, {pixel}, {pixel});"></span>'
    for pixel in pixels
)
left.html(
    '<div role="img" aria-label="8 × 8 source image" '
    'style="display:grid;grid-template-columns:repeat(8,1fr);'
    'grid-template-rows:repeat(8,1fr);width:min(100%,160px);aspect-ratio:1;'
    'outline:1px solid #767676;">'
    f"{cells}</div>"
)
left.caption("8 × 8 source image")
prediction = int(model.predict(digits.data[row : row + 1])[0])
right.metric("Prediction", str(prediction))
right.caption(f"Dataset label: {digit}")

st.subheader("Held-out evaluation")
macro, recall = st.columns(2)
macro.metric("Macro F1", f"{report['metrics']['macro_f1']:.2%}")
recall.metric("Lowest class recall", f"{report['metrics']['worst_class_recall']:.2%}")
st.caption(
    "This demo trains a model when the app starts and caches it after it passes evaluation. "
    "The sample browser uses the bundled scikit-learn Digits dataset."
)
st.link_button("View the MLOps project", "https://github.com/Vaibhav-0770/mlops-pipeline")
