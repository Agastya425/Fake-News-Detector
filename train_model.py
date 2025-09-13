# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# 1) Load dataset
# Replace with path to your CSV. Many public datasets exist (Kaggle has "fake_or_real_news" and other smaller sets).
df = pd.read_csv("fake_or_real_news.csv")  # columns: 'text' and 'label' (label: 'FAKE' or 'REAL')
df = df.dropna(subset=['text', 'label'])

# 2) Quick sampling if too large
# df = df.sample(20000, random_state=42)

X = df['text'].astype(str)
y = df['label'].map(lambda x: 1 if x.lower() == 'fake' else 0)  # 1 = fake, 0 = real

# 3) Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

# 4) Vectorize
vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1,2), stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 5) Train
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train_tfidf, y_train)

# 6) Evaluate
y_pred = clf.predict(X_test_tfidf)
print(classification_report(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

# 7) Save
joblib.dump({'vectorizer': vectorizer, 'model': clf}, "fake_news_model.pkl")
print("Model saved to fake_news_model.pkl")
