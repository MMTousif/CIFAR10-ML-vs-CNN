import json
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from ml_utils import extract_hog_features

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

st.set_page_config(
    page_title="CIFAR-10 | ML vs CNN",
    page_icon="🧠",
    layout="wide"
)

@st.cache_resource
def load_models():
    required = [
        MODEL_DIR / "cnn_model.keras",
        MODEL_DIR / "ml_hog_svm.joblib",
        MODEL_DIR / "class_names.json"
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Trained model file পাওয়া যায়নি: " + ", ".join(missing) +
            ". Colab notebook train করে trained_models_for_streamlit.zip extract করুন, "
            "তার models/ folder এই project-এর models/ folder-এ copy করুন।"
        )

    cnn = tf.keras.models.load_model(MODEL_DIR / "cnn_model.keras")
    ml_bundle = joblib.load(MODEL_DIR / "ml_hog_svm.joblib")
    with open(MODEL_DIR / "class_names.json", encoding="utf-8") as f:
        class_names = json.load(f)
    metrics_path = MODEL_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
    return cnn, ml_bundle, class_names, metrics

st.title("🧠 CIFAR-10: Machine Learning vs CNN")
st.write(
    "একই uploaded image-এ HOG + Linear SVM এবং CNN prediction চালিয়ে "
    "ফলাফল পাশাপাশি তুলনা করুন।"
)

try:
    cnn_model, ml_bundle, class_names, saved_metrics = load_models()
except Exception as e:
    st.error(str(e))
    st.stop()

st.caption("Supported input: JPG, JPEG, PNG. The uploaded image is resized to 32 × 32 RGB pixels.")

uploaded = st.file_uploader("একটি image upload করুন", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    resized = image.resize((32, 32))
    arr = np.asarray(resized, dtype=np.uint8)

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Uploaded image")
        st.image(image, use_container_width=True)
        st.caption("Model input: 32 × 32 RGB")

    if st.button("Run both models", type="primary", use_container_width=True):
        with st.spinner("দুইটি model prediction করছে..."):
            # ML: HOG -> saved scaler -> Linear SVM
            hog_features = extract_hog_features(np.expand_dims(arr, axis=0))
            hog_scaled = ml_bundle["scaler"].transform(hog_features)
            ml_prediction_id = int(ml_bundle["classifier"].predict(hog_scaled)[0])
            ml_label = class_names[ml_prediction_id]

            # LinearSVC margin is not a calibrated probability.
            decision_scores = ml_bundle["classifier"].decision_function(hog_scaled)
            ml_margin = float(np.max(decision_scores))

            # CNN: normalized image -> softmax output
            cnn_input = np.expand_dims(arr.astype("float32") / 255.0, axis=0)
            cnn_probs = cnn_model.predict(cnn_input, verbose=0)[0]
            cnn_prediction_id = int(np.argmax(cnn_probs))
            cnn_label = class_names[cnn_prediction_id]
            cnn_confidence = float(cnn_probs[cnn_prediction_id])

        st.divider()
        st.subheader("Prediction comparison")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### Machine Learning")
            st.metric("HOG + Linear SVM", ml_label)
            st.caption(f"Decision margin: {ml_margin:.4f} (not a probability)")
        with c2:
            st.markdown("### Deep Learning")
            st.metric("CNN", cnn_label)
            st.progress(cnn_confidence)
            st.caption(f"CNN softmax score: {cnn_confidence:.1%}")

        if ml_prediction_id == cnn_prediction_id:
            st.success(f"দুইটি model একমত: {ml_label}")
        else:
            st.warning(f"দুইটি model একমত নয় — ML: {ml_label} | CNN: {cnn_label}")

        st.subheader("CNN top-5 class scores")
        top_ids = np.argsort(cnn_probs)[::-1][:5]
        top_df = {
            "Class": [class_names[i] for i in top_ids],
            "CNN score": [float(cnn_probs[i]) for i in top_ids]
        }
        st.dataframe(top_df, use_container_width=True, hide_index=True)

else:
    st.info("Prediction শুরু করতে একটি ছবি upload করুন।")

if saved_metrics:
    st.divider()
    st.subheader("Training test-set comparison")
    st.caption(
        f"Dataset: {saved_metrics.get('dataset', 'CIFAR-10')} | "
        f"Common test images: {saved_metrics.get('test_images', 'N/A')}"
    )
    metrics = saved_metrics.get("model_metrics", {})
    if metrics:
        st.dataframe(metrics, use_container_width=True)
    agreement = saved_metrics.get("agreement")
    if agreement is not None:
        st.metric("Both models' agreement on test set", f"{agreement:.1%}")

st.divider()
st.caption("Educational image-classification demo. Uploaded images are processed for prediction by this app.")
