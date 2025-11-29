import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np

# Load Pretrained Model
model = MobileNetV2(weights='imagenet')

# Calorie Mapping
calorie_map = {
    "pizza": 266,
    "cheeseburger": 303,
    "hotdog": 290,
    "ice_cream": 207,
    "french_fries": 312,
    "cake": 239,
    "pasta": 131,
    "burrito": 206,
    "sandwich": 250,
    "bagel": 250
}

st.title("🍕 Food Recognition & Calorie Estimator")
st.write("Upload a food image to get prediction and calories.")

uploaded = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded:
    # Load & preprocess image
    img = image.load_img(uploaded, target_size=(224, 224))
    st.image(img, caption="Uploaded Image", width=250)

    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    # Predict
    preds = model.predict(x)
    decoded = decode_predictions(preds, top=3)[0]

    st.subheader("🔍 Predictions:")
    for name, label, prob in decoded:
        st.write(f"**{label}** – {prob*100:.2f}%")

    # Best Prediction
    best_label = decoded[0][1]

    # Estimate Calories
    if best_label in calorie_map:
        st.success(f"🍽 Detected Food: **{best_label}**")
        st.info(f"🔥 Estimated Calories: **{calorie_map[best_label]} kcal**")
    else:
        st.warning("❗ Calorie information not available for this food.")
