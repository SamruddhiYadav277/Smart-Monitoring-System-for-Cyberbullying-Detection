# File: utils/file_utils.py

import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "LinearSVC.pkl")
VOCAB_PATH = os.path.join(BASE_DIR, "tfidf_vector_vocabulary.pkl")

model = None
vectorizer = None

# Load vocabulary and rebuild vectorizer
try:
    with open(VOCAB_PATH, "rb") as f:
        vocab = pickle.load(f)

    vectorizer = TfidfVectorizer(vocabulary=vocab)
    print("✅ Vectorizer rebuilt from vocabulary")

except Exception as e:
    print("❌ Error rebuilding vectorizer:", e)

# Load model
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    print("✅ Model loaded successfully")
except Exception as e:
    print("❌ Error loading model:", e)


def is_bullying_text(text):
    if model is None or vectorizer is None:
        print("❌ Model or vectorizer not ready")
        return False

    if not text or text.strip() == "":
        return False

    try:
        X = vectorizer.fit_transform([text])  # IMPORTANT
        prediction = model.predict(X)[0]

        print("DEBUG Text:", text)
        print("DEBUG Prediction:", prediction)

        # LinearSVC usually uses:
        # 1 = bullying, -1 or 0 = non-bullying
        return int(prediction) == 1

    except Exception as e:
        print("❌ Error in bullying detection:", e)
        return False


def is_bullying_content(path, file_type):
    return False
