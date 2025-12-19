import pickle
import re
import string

# Reuse the preprocessing function from training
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

class FakeNewsPredictor:
    def __init__(self, model_path='model/classifier.pkl', vectorizer_path='model/tfidf.pkl'):
        try:
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            with open(vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)
        except FileNotFoundError:
            # Relative path fix for when running from backend folder
            with open('../' + model_path, 'rb') as f:
                self.model = pickle.load(f)
            with open('../' + vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)

    def predict(self, text):
        cleaned_text = wordopt(text)
        vectorized_text = self.vectorizer.transform([cleaned_text])
        prediction = self.model.predict(vectorized_text)
        
        # PassiveAggressiveClassifier doesn't have predict_proba by default
        # But we can use decision_function for a "confidence-like" score
        decision_score = self.model.decision_function(vectorized_text)[0]
        
        # Sigmoid to get something like probability (rough estimate)
        confidence = 1 / (1 + pow(2.71828, -abs(decision_score)))
        
        result = "Real" if prediction[0] == 1 else "Fake"
        return {
            "prediction": result,
            "confidence": round(float(confidence) * 100, 2),
            "score": float(decision_score)
        }

if __name__ == "__main__":
    predictor = FakeNewsPredictor()
    test_text = "Breaking: A flying saucer landed in the middle of New York City today."
    print(predictor.predict(test_text))
