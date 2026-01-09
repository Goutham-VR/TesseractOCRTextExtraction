import pandas as pd
import pickle
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def clean_text(text):
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text


# Load data
df = pd.read_csv("documentdataset.csv")
df["text"] = df["text"].apply(clean_text)

X = df["text"]
y = df["label"]

# Pipeline = Vectorizer + Model
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000
    )),
    ("clf", LogisticRegression(max_iter=1000))
])

# Train
pipeline.fit(X, y)

# Save model
with open("document_classifier.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("✅ Document classification model trained & saved")
