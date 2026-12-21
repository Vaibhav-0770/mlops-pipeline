import json
from pathlib import Path
from tempfile import TemporaryDirectory

from joblib import load
import numpy as np
from sklearn.datasets import load_digits
import streamlit as st

from train import REVIEWED_FEEDBACK, train, valid_pixels


@st.cache_resource
def drawing_component(js):
    return st.components.v2.component(
        "draw_digit",
        html="""
            <canvas width="192" height="192" aria-label="Digit drawing canvas"></canvas>
            <div class="controls">
                <button type="button" data-predict disabled>Predict drawing</button>
                <button type="button" data-clear>Clear drawing</button>
            </div>
        """,
        css="""
            canvas {
                display: block;
                width: min(100%, 240px);
                height: auto;
                aspect-ratio: 1;
                background: #000;
                outline: 1px solid #767676;
                cursor: crosshair;
                touch-action: none;
            }
            .controls { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .75rem; }
            button {
                padding: .45rem .75rem;
                border: 1px solid var(--st-border-color, #767676);
                border-radius: .5rem;
                background: var(--st-background-color);
                color: var(--st-text-color);
                font: inherit;
                cursor: pointer;
            }
            button:disabled { opacity: .5; cursor: default; }
        """,
        js=js,
    )


@st.cache_resource
def demo_model(feedback_data):
    with TemporaryDirectory() as directory:
        runs = Path(directory)
        feedback_file = runs / "reviewed-feedback.json"
        feedback_file.write_bytes(feedback_data)
        report = train(runs, 1.0, feedback_file)
        if not report["gate"]["passed"]:
            return None, report
        return load(runs / report["run_id"] / "model.joblib"), report


def pixel_preview(pixels, label):
    grayscale = (np.asarray(pixels) * (255 / 16)).astype(np.uint8)
    cells = "".join(
        f'<span style="background-color: rgb({pixel}, {pixel}, {pixel});"></span>'
        for pixel in grayscale
    )
    st.html(
        f'<div role="img" aria-label="{label}" '
        'style="display:grid;grid-template-columns:repeat(8,1fr);'
        'grid-template-rows:repeat(8,1fr);width:min(100%,160px);aspect-ratio:1;'
        'outline:1px solid #767676;">'
        f"{cells}</div>"
    )
    st.caption(label)


st.set_page_config(page_title="MLOps Pipeline · Digit Classifier")
st.title("Handwritten digit classifier")

with st.spinner("Training and checking the demo model…"):
    model, report = demo_model(REVIEWED_FEEDBACK.read_bytes())
if model is None:
    st.error("The demo model did not pass the quality gate.")
    st.stop()

mode = st.radio("Input", ["Browse examples", "Draw a digit"], horizontal=True)
if mode == "Browse examples":
    digits = load_digits()
    digit = st.selectbox("Sample digit", options=list(range(10)))
    samples = np.flatnonzero(digits.target == digit)
    sample = st.slider("Example", min_value=1, max_value=len(samples), value=1)
    st.caption(
        "The slider picks a different handwritten sample of the same digit. "
        "Some 8×8 images naturally look blurrier than others."
    )
    row = samples[sample - 1]

    left, right = st.columns(2)
    with left:
        pixel_preview(digits.data[row], "8 × 8 source image")
    prediction = int(model.predict(digits.data[row : row + 1])[0])
    right.metric("Prediction", str(prediction))
    right.caption(f"Dataset label: {digit}")
else:
    st.write("Draw a single digit from 0 to 9, then select **Predict drawing**.")
    js = Path(__file__).with_name("digit_canvas.mjs").read_text(encoding="utf-8")
    left, right = st.columns(2)
    with left:
        drawing = drawing_component(js)(key="digit_canvas", on_pixels_change=lambda: None)
    pixels = drawing.pixels
    feedback = st.session_state.setdefault("drawing_feedback", {})
    if valid_pixels(pixels):
        predicted_digit = int(model.predict([pixels])[0])
        probabilities = model.predict_proba([pixels])[0]
        predicted_index = int(np.flatnonzero(model.classes_ == predicted_digit)[0])
        with right:
            pixel_preview(pixels, "8 × 8 model input")
            prediction, confidence = st.columns(2)
            prediction.metric("Prediction", str(predicted_digit))
            confidence.metric("Model confidence", f"{probabilities[predicted_index]:.1%}")
            st.caption("The model can be confident and still be wrong on a sketch.")

        drawing_key = tuple(pixels)
        saved = feedback.get(drawing_key)
        with st.form(f"drawing_feedback_{drawing_key}"):
            label = st.selectbox("Which number did you draw?", list(range(10)),
                                 index=saved["label"] if saved else None)
            submitted = st.form_submit_button("Record answer")
        if submitted and label is not None:
            feedback[drawing_key] = {
                "pixels": pixels,
                "label": label,
                "prediction": predicted_digit,
                "model_run_id": report["run_id"],
            }
        saved = feedback.get(drawing_key)
        if saved:
            if saved["label"] == saved["prediction"]:
                st.success(f"Matched your answer of {saved['label']}.")
            else:
                st.info(f"Recorded: you drew {saved['label']}, and the model predicted {saved['prediction']}.")
        else:
            st.caption("Answers stay in this session. Download your corrections if you want to share them.")

    if feedback:
        corrections = [row for row in feedback.values() if row["label"] != row["prediction"]]
        st.caption(f"Session feedback: {len(feedback) - len(corrections)} matches, {len(corrections)} corrections.")
        if corrections:
            st.download_button(
                "Download corrections",
                data=json.dumps({"examples": corrections}, indent=2),
                file_name="digit-corrections.json",
                mime="application/json",
                on_click="ignore",
            )

st.subheader("Held-out evaluation")
macro, recall = st.columns(2)
macro.metric("Macro F1", f"{report['metrics']['macro_f1']:.2%}")
recall.metric("Lowest class recall", f"{report['metrics']['worst_class_recall']:.2%}")
st.caption(
    "This demo trains a model when the app starts and caches it after it passes evaluation. "
    "The sample browser uses the bundled scikit-learn Digits dataset."
)
st.link_button("View the MLOps project", "https://github.com/Vaibhav-0770/mlops-pipeline")
