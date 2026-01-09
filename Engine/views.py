from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
import os
import re
import pytesseract
from PIL import Image
from django.conf import settings
from pdf2image import convert_from_path

import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
ALLOWED_EXTENSIONS = ['.pdf', '.png', '.jpg', '.jpeg', '.svg']

# Home Page--------------------------------------------------------------------------------------
def HomePage(request):
    return render(request, 'HomePage.html')


# extract text only------------------------------------------------------------------------------

def DetectText(request):
    if request.method == 'POST':
        file = request.FILES.get('image')

        if file:
            ext = os.path.splitext(file.name)[1].lower()

            if ext not in ALLOWED_EXTENSIONS:
                return render(request, 'DetectText.html', {
                    'error': 'Unsupported file format'
                })

            file_path = os.path.join(settings.MEDIA_ROOT, file.name)

            # Save file
            with open(file_path, 'wb+') as f:
                for chunk in file.chunks():
                    f.write(chunk)

            extracted_text = ""

            # 🖼 IMAGE FILES
            if ext in ['.png', '.jpg', '.jpeg']:
                img = Image.open(file_path)
                extracted_text = pytesseract.image_to_string(img)

            # 📄 PDF FILES
            elif ext == '.pdf':
                pages = convert_from_path(file_path)
                for page in pages:
                    extracted_text += pytesseract.image_to_string(page)

            # 🎨 SVG FILES (NOT DIRECTLY SUPPORTED)
            elif ext == '.svg':
                extracted_text = "SVG files are not supported directly for OCR. Convert SVG to PNG first."

            return render(request, 'DetectText.html', {
                'text': extracted_text
            })

    return render(request, 'DetectText.html')

#extract text and identify document type Rule Based-------------------------------------------------------

def DetectDocument(request):
    if request.method == 'POST':
        file = request.FILES.get('document')

        if not file:
            return render(request, 'DetectDocument.html', {
                'error': 'No file uploaded'
            })

        ext = os.path.splitext(file.name)[1].lower()

        if ext not in ALLOWED_EXTENSIONS:
            return render(request, 'DetectDocument.html', {
                'error': 'Unsupported file format'
            })

        file_path = os.path.join(settings.MEDIA_ROOT, file.name)

        # Save file
        with open(file_path, 'wb+') as f:
            for chunk in file.chunks():
                f.write(chunk)

        extracted_text = ""
        doctype = "Unknown Document"

        # 🖼 IMAGE FILES
        if ext in ['.png', '.jpg', '.jpeg']:
            with Image.open(file_path) as img:
                extracted_text = pytesseract.image_to_string(img)

        # 📄 PDF FILES
        elif ext == '.pdf':
            pages = convert_from_path(file_path)
            for page in pages:
                extracted_text += pytesseract.image_to_string(page)

        # 🎨 SVG FILES
        elif ext == '.svg':
            extracted_text = "SVG files are not supported for OCR."

        # Detect document type ONLY if OCR text exists
        if extracted_text.strip():
            doctype = identify_document(extracted_text)

        return render(request, 'DetectDocument.html', {
            'text': extracted_text,
            'doctype': doctype
        })

    return render(request, 'DetectDocument.html')


# ---------------- TEXT CLEANING ----------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text


# ---------------- DOCUMENT IDENTIFICATION ----------------
def identify_document(text):
    text = clean_text(text)

    # Aadhaar Card
    if (
        ("aadhaar" in text or "government of india" in text) and
        re.search(r'\d{4}\s\d{4}\s\d{4}', text)
    ):
        return "Aadhaar Card"

    # PAN Card
    if (
        "income tax department" in text or
        re.search(r'[A-Z]{5}[0-9]{4}[A-Z]', text.upper())
    ):
        return "PAN Card"

    # Passport
    if (
        "passport" in text or
        "republic of india" in text
    ):
        return "Passport"

    # Driving License
    if (
        "driving licence" in text or
        "driving license" in text or
        "transport department" in text or
        "dl no" in text
    ):
        return "Driving License"

    return "Unknown Document"

# Machine Learning Based Document Type Detection-------------------------------------------------------

MODEL_PATH = os.path.join(
    settings.BASE_DIR,
    "Model",
    "ml",
    "document_classifier.pkl"
)

doc_model = None
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        doc_model = pickle.load(f)


# ---------------- ML-BASED DOCUMENT IDENTIFICATION ----------------
def ml_identify_document(text):
    if not doc_model:
        return "Model not trained", 0.0

    prediction = doc_model.predict([text])[0]
    confidence = max(doc_model.predict_proba([text])[0])

    # Low confidence threshold
    if confidence < 0.025:
        return "Unknown Document", confidence

    return prediction, confidence


# ---------------- TRAIN DOCUMENT TYPE MODEL VIEW ----------------
def TrainDocTypeML(request):

    if request.method == 'POST':
        button = request.POST.get('button')

        # ================= TRAIN MODEL =================
        if button == 'Train':

            df = pd.read_csv(
                os.path.join(settings.BASE_DIR, "documentdataset.csv")
            )

            df["text"] = df["text"].apply(clean_text)

            X = df["text"]
            y = df["label"]

            pipeline = Pipeline([
                ("tfidf", TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=5000
                )),
                ("clf", LogisticRegression(max_iter=1000))
            ])

            pipeline.fit(X, y)

            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

            with open(MODEL_PATH, "wb") as f:
                pickle.dump(pipeline, f)

            global doc_model
            doc_model = pipeline

            return render(request, 'TrainDocTypeML.html', {
                'message': '✅ Model trained and saved successfully'
            })

        # ================= DETECT DOCUMENT =================
        elif button == 'Detect':

            if not doc_model:
                return render(request, 'TrainDocTypeML.html', {
                    'error': '⚠ Model not trained yet'
                })

            file = request.FILES.get('document')
            if not file:
                return render(request, 'TrainDocTypeML.html', {
                    'error': 'No file uploaded'
                })

            ext = os.path.splitext(file.name)[1].lower()
            if ext not in ALLOWED_EXTENSIONS:
                return render(request, 'TrainDocTypeML.html', {
                    'error': 'Unsupported file format'
                })

            file_path = os.path.join(settings.MEDIA_ROOT, file.name)

            with open(file_path, 'wb+') as f:
                for chunk in file.chunks():
                    f.write(chunk)

            extracted_text = ""

            if ext in ['.png', '.jpg', '.jpeg']:
                with Image.open(file_path) as img:
                    extracted_text = pytesseract.image_to_string(img)

            elif ext == '.pdf':
                pages = convert_from_path(file_path)
                for page in pages:
                    extracted_text += pytesseract.image_to_string(page)

            elif ext == '.svg':
                return render(request, 'TrainDocTypeML.html', {
                    'error': 'SVG not supported'
                })

            cleaned_text = clean_text(extracted_text)
            doc_type, confidence = ml_identify_document(cleaned_text)

            return render(request, 'TrainDocTypeML.html', {
                'doc_type': doc_type,
                'confidence': f"{confidence*100:.2f}%",
                'input_text': cleaned_text
            })

    return render(request, 'TrainDocTypeML.html')
