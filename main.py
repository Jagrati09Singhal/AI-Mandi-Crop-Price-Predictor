from fastapi import FastAPI
from data_ingestion import fetch_30_day_data
from predictor import MandiPredictor
import numpy as np
app = FastAPI()
model_engine = MandiPredictor()

@app.get("/")
async def root():
    return {"message": "AI Mandi API is running"}

@app.get("/health")
async def health_check():
    return {"status": "ok"}

@app.get("/predict/{commodity}")
async def get_prediction(commodity: str, oi_target: float = 2700):
    # 1. Ingest 
    recent_data = fetch_30_day_data(commodity)
    
    # 2. Predict 
    dates, prices = model_engine.predict_next_week(recent_data, oi_target_price=oi_target)
    
    # 3. Formulate Response 
    response = []
    for d, p in zip(dates, prices):
        response.append({"date": d.strftime('%Y-%m-%d'), "predicted_price": round(p, 2)})
        
    # Generate Sell/Hold Recommendation 
    avg_price = np.mean(prices)
    current = recent_data['y'].iloc[-1]
    recommendation = "HOLD" if avg_price > current else "SELL"
    
    return {
        "commodity": commodity,
        "forecast": response,
        "avg_predicted_price": avg_price,
        "recommendation": recommendation,
        "confidence": "High" # Based on FR11 
    }