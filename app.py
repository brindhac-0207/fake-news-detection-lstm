from flask import Flask, render_template, request
import pickle
import numpy as np
import re
import string

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load Model
model = load_model("models/fake_news_model.keras")

# Load Tokenizer
with open("models/tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)

MAX_LENGTH = 200


# Text Cleaning Function
def clean_text(text):

    text = text.lower()

    text = re.sub(r'<.*?>', '', text)

    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    text = re.sub(r'\d+', '', text)

    text = text.translate(str.maketrans('', '', string.punctuation))

    text = re.sub(r'\s+', ' ', text).strip()

    return text


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    news = request.form["news"]

    cleaned = clean_text(news)

    sequence = tokenizer.texts_to_sequences([cleaned])

    padded = pad_sequences(sequence, maxlen=MAX_LENGTH)

    prediction = model.predict(padded, verbose=0)[0][0]
    print("="*50)
    print("Input:", news)
    print("Cleaned:", cleaned)
    print("Prediction:", prediction)
    print("="*50)

    if prediction >= 0.5:
        result = "✅ REAL NEWS"
        confidence = prediction * 100
    else:
        result = "❌ FAKE NEWS"
        confidence = (1 - prediction) * 100

    return render_template(
        "index.html",
        prediction=result,
        confidence=round(confidence, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)