import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image

st.set_page_config(page_title="Deepfake Face Detector", page_icon="🕵️")

@st.cache_resource
def load_my_model():
    return load_model('/content/deepfake_model_v1.h5')

model = load_my_model()

st.title("🕵️ Deepfake Face Detector")
st.write("Upload a face image and the model will predict whether it's REAL or FAKE (AI-generated).")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption='Uploaded Image', width=300)

    img_resized = img.resize((128, 128))
    img_array = img_to_array(img_resized)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        label = "REAL"
        confidence = prediction * 100
    else:
        label = "FAKE"
        confidence = (1 - prediction) * 100

    st.subheader(f"Prediction: **{label}**")
    st.write(f"Confidence: {confidence:.2f}%")
    st.progress(int(confidence))
