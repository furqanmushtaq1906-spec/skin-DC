import os
import pickle

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from google import genai
from google.genai import types

# ---------------- EDIT THESE TO MATCH YOUR TRAINING ----------------
MODEL_PATH = "classifier (2).pkl"

# Class names in the SAME ORDER as during training, e.g. ["Acne", "Eczema", ...]
# With Keras flow_from_directory, check train_generator.class_indices
CLASS_NAMES = []

# Pixel scaling used in training: "0-1", "0-255" or "-1-1"
SCALING = "0-1"

DEFAULT_SIZE = (224, 224)   # used only if the model does not report its input size
# -------------------------------------------------------------------

st.set_page_config(page_title="Skin Disease Detection", page_icon="🩺", layout="centered")

st.markdown("""
<style>
    .hero {
        padding: 1.75rem 1.5rem;
        border-radius: 16px;
        background: #234e52;
        margin-bottom: 1rem;
    }
    .hero h1 { color: #ffffff; font-size: 2.1rem; margin: 0; padding: 0; }
    .hero p { color: #d5ecea; margin: 0.5rem 0 0 0; }
    .result-box {
        padding: 1.25rem 1.5rem;
        border-left: 6px solid #c96f5a;
        border-radius: 8px;
        background: rgba(201, 111, 90, 0.12);
        margin: 1rem 0;
    }
    .disease { font-size: 2rem; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


def get_default_api_key():
    """Fetch GEMINI_API_KEY from Streamlit secrets or environment variables"""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "")


@st.cache_resource
def load_model():
    """Load the trained skin disease model"""
    try:
        with open(MODEL_PATH, "rb") as file:
            return pickle.load(file)
    except FileNotFoundError:
        st.error(f"❌ Model file '{MODEL_PATH}' not found.")
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
    return None


def is_skin_image(uploaded_file, api_key):
    """Use Gemini to check that the photo is a close-up of human skin"""
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=uploaded_file.getvalue(),
                                      mime_type=uploaded_file.type or "image/jpeg"),
                "Is this a clear close-up photo of human skin (healthy or with a "
                "skin condition)? Reply with ONLY 'YES' or 'NO'.",
            ],
        )
        return response.text.strip().upper().startswith("YES"), None
    except Exception as e:
        return False, str(e)


def load_image(uploaded_file):
    uploaded_file.seek(0)
    img = ImageOps.exif_transpose(Image.open(uploaded_file))
    return img.convert("RGB")


def preprocess_image(img, model):
    """Resize and scale the colour photo to match the model's input"""
    shape = getattr(model, "input_shape", None)
    n_features = getattr(model, "n_features_in_", None)

    if shape is not None:                       # Keras: (None, H, W, C)
        _, height, width, channels = shape
    elif n_features:                            # scikit-learn: flat square image
        channels = 3 if int((n_features / 3) ** 0.5) ** 2 * 3 == n_features else 1
        height = width = int((n_features / channels) ** 0.5)
    else:
        (height, width), channels = DEFAULT_SIZE, 3

    resized = img.resize((width, height), Image.LANCZOS)
    if channels == 1:
        resized = resized.convert("L")
    pixels = np.array(resized, dtype="float32")

    if SCALING == "0-1":
        pixels /= 255.0
    elif SCALING == "-1-1":
        pixels = pixels / 127.5 - 1.0

    if channels == 1:
        pixels = pixels[..., np.newaxis]
    if shape is None and n_features:
        return pixels.reshape(1, -1)
    return pixels[np.newaxis, ...]


def class_name(label):
    """Turn a class index or label into a readable name"""
    if isinstance(label, (int, np.integer)):
        if 0 <= label < len(CLASS_NAMES):
            return CLASS_NAMES[label]
        return f"Class {label}"
    return str(label)


def predict(data, model):
    """Return a list of (name, probability or None), best first"""
    if hasattr(model, "predict_proba"):         # scikit-learn
        probs = np.asarray(model.predict_proba(data))[0]
        labels = list(model.classes_)
    else:
        result = np.asarray(model.predict(data)).ravel()
        if result.size == 1:
            value = result[0]
            if result.dtype.kind == "f" and 0 <= value <= 1:   # sigmoid output
                probs = np.array([1 - value, value])
            else:                                              # label only
                label = int(value) if result.dtype.kind in "iuf" else value
                return [(class_name(label), None)]
        else:
            probs = result
            if probs.min() < 0 or not np.isclose(probs.sum(), 1, atol=0.01):
                exp = np.exp(probs - probs.max())              # logits to probabilities
                probs = exp / exp.sum()
        labels = list(range(len(probs)))

    order = np.argsort(probs)[::-1]
    return [(class_name(labels[i]), float(probs[i])) for i in order]


def main():
    default_key = get_default_api_key()
    with st.sidebar:
        st.header("⚙️ Settings")
        use_gemini = st.toggle("Check photo with Gemini", value=bool(default_key),
                               help="Sends your photo to Google to confirm it shows skin.")
        api_key = default_key
        if use_gemini and not default_key:
            api_key = st.text_input("Gemini API Key", type="password")

    st.markdown("""
    <div class="hero">
        <h1>🩺 Skin Disease Detection</h1>
        <p>Upload a close-up skin photo for an AI screening estimate</p>
    </div>
    """, unsafe_allow_html=True)

    st.info("This is an educational project, not a medical diagnosis. "
            "Please see a dermatologist about any skin concern.")

    model = load_model()

    with st.expander("📋 Instructions"):
        st.write("""
- Take a sharp, close-up photo of the affected skin in good light.
- Keep the area in the centre and avoid filters.
- Do not include your face or other identifying details if possible.
        """)

    upload_tab, camera_tab = st.tabs(["📁 Upload Image", "📷 Use Camera"])
    with upload_tab:
        uploaded = st.file_uploader("Choose a skin photo", type=["png", "jpg", "jpeg", "jfif"])
    with camera_tab:
        photo = st.camera_input("Take a photo") if st.toggle("Turn on camera") else None

    source = photo or uploaded

    if source is not None:
        img = load_image(source)
        st.image(img, caption="Your photo", width="stretch")

        if st.button("Analyze skin photo", type="primary", width="stretch"):
            if model is None:
                st.error("❌ Model not available.")
                st.stop()

            if use_gemini:
                if not api_key:
                    st.warning("⚠️ Enter your Gemini API Key or turn off the check.")
                    st.stop()
                with st.spinner("Checking the photo..."):
                    valid, error = is_skin_image(source, api_key)
                if error:
                    st.error(f"❌ Gemini API Error: {error}")
                    st.stop()
                if not valid:
                    st.error("🚫 Please upload a clear close-up photo of skin.")
                    st.stop()

            try:
                with st.spinner("Analyzing..."):
                    results = predict(preprocess_image(img, model), model)
            except Exception as e:
                st.error(f"❌ Error making prediction: {e}")
                st.stop()

            name, prob = results[0]
            st.markdown(f"""
            <div class="result-box">
                <div>Most likely match</div>
                <div class="disease">{name}</div>
            </div>
            """, unsafe_allow_html=True)

            if prob is not None:
                for label, p in results[:3]:
                    st.progress(min(p, 1.0), text=f"{label}: {p:.1%}")
                if prob < 0.6:
                    st.warning("The model is unsure. Try a clearer photo and consult a doctor.")

            if not CLASS_NAMES:
                st.warning("Disease names are not set. Fill in CLASS_NAMES in app.py.")

            st.caption("A changing, bleeding, painful or fast-spreading spot needs a doctor "
                       "promptly, whatever this app says.")

    st.markdown("---")
    st.caption("Built with Streamlit, your trained model and Gemini AI")


if __name__ == "__main__":
    main()
