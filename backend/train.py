import pandas as pd
import numpy as np
import pickle
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

def wordopt(text):
    text = text.lower()
    text = re.sub('\[.*?\]', '', text)
    text = re.sub("\\W", " ", text)
    text = re.sub('https?://\S+|www\.\S+', '', text)
    text = re.sub('<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub('\n', '', text)
    text = re.sub('\w*\d\w*', '', text)
    return text

def train_model():
    print("Loading data...")
    try:
        df_fake = pd.read_csv("data/fake.csv")
        df_true = pd.read_csv("data/real.csv")
    except FileNotFoundError:
        # Fallback if the curl is still running or failed
        print("Data files not found. Using subset from full files if available...")
        df_fake = pd.read_csv("data/fake_full.csv").head(5000)
        df_true = pd.read_csv("data/real_full.csv").head(5000)

    df_fake["class"] = 0
    df_true["class"] = 1

    # Removing last 10 rows for manual testing if needed, though we usually use train_test_split
    df_fake_manual_testing = df_fake.tail(10)
    df_true_manual_testing = df_true.tail(10)

    df_fake = df_fake.iloc[:-10]
    df_true = df_true.iloc[:-10]

    df_merge = pd.concat([df_fake, df_true], axis =0 )
    
    # Selecting relevant columns
    df = df_merge[['text', 'class']]
    
    print("Preprocessing text...")
    df['text'] = df['text'].apply(wordopt)

    x = df['text']
    y = df['class']

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25)

    print("Vectorizing...")
    tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
    xv_train = tfidf_vectorizer.fit_transform(x_train)
    xv_test = tfidf_vectorizer.transform(x_test)

    print("Training PassiveAggressiveClassifier...")
    pac = PassiveAggressiveClassifier(max_iter=50)
    pac.fit(xv_train, y_train)

    y_pred = pac.predict(xv_test)
    score = accuracy_score(y_test, y_pred)
    print(f'Accuracy: {round(score*100,2)}%')

    # Save the model and vectorizer
    print("Saving model and vectorizer...")
    with open('model/classifier.pkl', 'wb') as f:
        pickle.dump(pac, f)
    with open('model/tfidf.pkl', 'wb') as f:
        pickle.dump(tfidf_vectorizer, f)
    
    print("Training complete.")

if __name__ == "__main__":
    train_model()
