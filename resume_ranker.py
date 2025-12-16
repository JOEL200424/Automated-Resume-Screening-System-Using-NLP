
import os
import fitz
import string
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

resume_texts = []
resume_names = []

for file in os.listdir("resumes"):
    if file.endswith(".pdf"):
        text = extract_text_from_pdf(f"resumes/{file}")
        text = preprocess_text(text)
        resume_texts.append(text)
        resume_names.append(file)

with open("job_description.txt", "r") as f:
    job_description = preprocess_text(f.read())

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform([job_description] + resume_texts)

scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]

ranked = sorted(zip(resume_names, scores), key=lambda x: x[1], reverse=True)

print("Ranked Resumes:")
for i, (name, score) in enumerate(ranked, 1):
    print(f"{i}. {name} - Score: {score:.2f}")
