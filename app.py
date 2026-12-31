import os
import pickle

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from google import genai
from google.genai import types

MODEL_PATH = "classifier (3).pkl"
IMAGE_SIZE = (64, 64)   # same as training

st.set_page_config(page_title="Malaria Detection", page_icon="🔬", layout="centered")

st.markdown("""
<style>
    .hero { padding: 1.75rem 1.5rem; border-radius: 16px; background: #3b2f63; margin-bottom: 1rem; }
    .hero h1 { color: #ffffff; font-size: 2.1rem; margin: 0; padding: 0; }
    .hero p { color: #e3dcf7; margin: 0.5rem 0 0 0; }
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
    try:
        with open(MODEL_PATH, "rb") as file:
            return pickle.load(file)
    except FileNotFoundError:
        st.error(f"❌ Model file '{MODEL_PATH}' not found.")
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
    return None


def is_blood_cell(uploaded_file, api_key):
    """Use Gemini to check that the image is a stained blood cell"""
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=uploaded_file.getvalue(),
                                      mime_type=uploaded_file.type or "image/png"),
                "Is this a microscope image of a single stained red blood cell, "
                "possibly on a black background? Reply with ONLY 'YES' or 'NO'.",
            ],
        )
        return response.text.strip().upper().startswith("YES"), None
    except Exception as e:
        return False, str(e)


def preprocess_image(img):
    # Pixels stay 0-255 because the model has its own Rescaling layer
    resized = img.resize(IMAGE_SIZE, Image.BILINEAR)
    return np.array(resized, dtype="float32")[np.newaxis, ...]


def main():
    default_key = get_default_api_key()
    with st.sidebar:
        st.header("⚙️ Settings")
        use_gemini = st.toggle("Check image with Gemini", value=bool(default_key))
        api_key = default_key
        if use_gemini and not default_key:
            api_key = st.text_input("Gemini API Key", type="password")

    st.markdown("""
    <div class="hero">
        <h1>🔬 Malaria Detection</h1>
        <p>CNN screening of blood cell images</p>
    </div>
    """, unsafe_allow_html=True)

    st.info("Educational project only. Malaria must be confirmed by a lab test.")

    model = load_model()

    uploaded = st.file_uploader("Upload a single blood cell image",
                                type=["png", "jpg", "jpeg"])
    if uploaded is None:
        return

    img = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    st.image(img, caption="Your image", width=250)

    if not st.button("Analyze cell", type="primary", width="stretch"):
        return

    if model is None:
        st.error("❌ Model not available.")
        st.stop()

    if use_gemini:
        if not api_key:
            st.warning("⚠️ Enter your Gemini API Key or turn off the check.")
            st.stop()
        with st.spinner("Checking the image..."):
            valid, error = is_blood_cell(uploaded, api_key)
        if error:
            st.error(f"❌ Gemini API Error: {error}")
            st.stop()
        if not valid:
            st.error("🚫 Please upload a microscope image of a single blood cell.")
            st.stop()

    # Training order: 0 = Parasitized, 1 = Uninfected
    uninfected = float(model.predict(preprocess_image(img), verbose=0)[0][0])
    infected = 1 - uninfected

    if infected >= 0.5:
        st.error("🦠 Parasitized: signs of malaria parasite detected")
    else:
        st.success("✅ Uninfected: no parasite detected in this cell")

    st.progress(min(infected, 1.0), text=f"Parasitized: {infected:.1%}")
    st.progress(min(uninfected, 1.0), text=f"Uninfected: {uninfected:.1%}")

    if max(infected, uninfected) < 0.8:
        st.warning("The model is unsure about this cell.")
    st.caption("One cell cannot rule out malaria. If you have fever or chills, see a doctor.")


if __name__ == "__main__":
    main()
