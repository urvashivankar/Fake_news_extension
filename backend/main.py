from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from .predictor import FakeNewsPredictor
import uvicorn

app = FastAPI(title="Fake News Detector API")

# Enable CORS for Chrome Extension
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = FakeNewsPredictor()

class NewsRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    status: str

@app.get("/")
async def root():
    return {"message": "Fake News Detector API is running"}

@app.post("/predict", response_model=PredictionResponse)
async def predict_news(request: NewsRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    try:
        result = predictor.predict(request.text)
        return {
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
