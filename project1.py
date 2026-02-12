import cv2
import streamlit as st
import numpy as np
import tensorflow as tf
import requests
from bs4 import BeautifulSoup

st.title("🍎 Fruit Calorie Predictor")

model = tf.keras.applications.MobileNetV2(weights='imagenet')

def preprocess_image(image):
    image = cv2.resize(image, (224, 224))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = np.expand_dims(image, axis=0)
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image

def fetch_calories(prediction):
    try:
        url = 'https://www.google.com/search?q=calories in ' + prediction
        req = requests.get(url).text
        scrap = BeautifulSoup(req, 'html.parser')
        calories = scrap.find("div", class_="BNeawe iBp4i AP7Wnd").text
        return calories
    except:
        return "Calories not found"

uploaded_file = st.file_uploader("Upload a fruit image", type=["jpg","png","jpeg"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    processed = preprocess_image(image)
    predictions = model.predict(processed)
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(predictions, top=1)

    fruit_name = decoded[0][0][1]

    st.success(f"Predicted Fruit: {fruit_name}")

    calories = fetch_calories(fruit_name)
    st.info(f"Calories: {calories}")