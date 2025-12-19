# Fake News Detection System 📰⚖️

A full-stack application that uses Machine Learning (Passive Aggressive Classifier) to detect fake news from text or URLs.

## 🚀 Features
- **ML Model**: Trained on the ISOT dataset with 99%+ accuracy.
- **FastAPI Backend**: High-performance API for real-time predictions.
- **Chrome Extension**: Analyze news directly from your browser with a premium dark-themed UI.

## 🛠️ Tech Stack
- **Backend**: Python, FastAPI, Scikit-Learn, Pandas.
- **Frontend**: HTML5, CSS3 (Glassmorphism), JavaScript.
- **Model**: TF-IDF Vectorization + Passive Aggressive Classifier.

## 📁 Project Structure
```
fake-news-detector/
├── data/           # Fake and Real news datasets
├── model/          # Saved .pkl models
├── backend/        # FastAPI server and Predictor logic
├── extension/      # Chrome Extension files
├── requirements.txt
└── README.md
```

## ⚙️ Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Backend
```bash
uvicorn backend.main:app --reload
```
The API will be available at `http://localhost:8000`.

### 3. Load Chrome Extension
1. Open Chrome and go to `chrome://extensions/`.
2. Enable **Developer mode** (top right).
3. Click **Load unpacked**.
4. Select the `extension/` folder from this project.

## 🧪 Testing
- **Manual Text**: Copy-paste any news snippet into the extension and click "Analyze Text".
- **Current Page**: Click "Check Current Page" to automatically extract text from the active tab.

## 📊 Model Performance
The model was trained on ~45,000 articles and achieved:
- **Accuracy**: 99.31%
- **Algorithm**: Passive Aggressive Classifier
- **Feature Extraction**: TF-IDF Vectorizer
