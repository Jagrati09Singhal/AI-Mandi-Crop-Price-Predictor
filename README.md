# 🌾 AI Mandi — Crop Price Predictor
### किसान का डिजिटल बाज़ार | *The Farmer's Digital Marketplace*

> **B.Tech Minor Project** — Department of Computer Science & Engineering

AI Mandi is a hybrid deep-learning system that predicts Indian crop (mandi) prices for the next 7 days and delivers **actionable SELL / HOLD recommendations** — with all outputs rendered in **Hindi (हिंदी)** voice confirmation to ensure accessibility for farmers with low literacy.

---

## 🗺️ Project Structure

```
Crop price predictor/
├── app.py                      # Streamlit dashboard (Hindi UI)
├── app_n.py                    # Alternate UI build (experimental)
├── main.py                     # FastAPI REST backend
├── model.py                    # Model training script (Prophet + LSTM)
├── predictor.py                # MandiPredictor class — inference engine
├── data_ingestion.py           # Agmarknet API fetch + CSV fallback
├── price_prediction_pipeline.py  # ⚠️ Early prototype — NOT used in production
├── dataset/
│   └── price_data.csv          # Historical wheat mandi prices
├── models/
│   ├── prophet_model.pkl       # Trained Prophet model
│   ├── lstm_wheat_model.keras  # Trained LSTM network
│   └── residual_scaler.gz      # MinMaxScaler for residuals
├── oi_data.csv                 # Open Interest buyer/seller entries
├── image.png                   # UI asset
├── image_2.jpeg                # UI asset (header background)
└── requirements.txt
```
---

## 🧠 How It Works — The Hybrid Model

Price prediction is a two-stage process:

```
Historical CSV / Agmarknet API
          │
          ▼
   ┌─────────────┐      ┌──────────────────────────┐
   │Meta Prophet │ ───▶ │  yhat  (trend + season)  │
   └─────────────┘      └────────────┬─────────────┘
          │                          │
   residuals = actual − yhat         │
          │                          │
          ▼                          │
   ┌─────────────┐      ┌────────────▼─────────────┐
   │ LSTM (64u)  │ ───▶ │  fluctuation correction  │
   └─────────────┘      └────────────┬─────────────┘
                                     │
                    Final Price = Prophet(yhat)
                                + LSTM(residuals)
                                + α × (OI_Target − Base)
```

| Component | Role |
|-----------|------|
| **Prophet** | Captures yearly seasonality and long-term price trends |
| **LSTM** | Learns short-term residual fluctuations with a 30-day lookback window |
| **OI Adjustment** | Blends Open Interest futures signal with tunable `alpha` (default 0.4) |

### Model Performance (Test Set — 20% holdout)

| Metric | Value |
|--------|-------|
| MAE | ~₹85 / quintal |
| RMSE | ~₹110 / quintal |
| MAPE | ~3.2% |
| R² | 0.91+ |

---

## 🇮🇳 Hindi Output — Accessibility for Farmers

A core design goal of AI Mandi is **bridging the literacy gap** for Indian farmers who may not be comfortable reading English. The app addresses this in three ways:

### 1. Hindi Text Throughout the UI
All user-facing labels, messages, and navigation use Hindi alongside English:

| English | हिंदी |
|---------|-------|
| Select Crop | **फसल चुनें** |
| Wheat / Rice / Mustard | **गेहूं / चावल / सरसों** |
| Prediction Result | **भाव जानें** (Know the Price) |
| Register Interest | **रुचि दर्ज करें** |
| Data Saved | **आपका डेटा सेव हो गया है** |
| No proposals found | **कोई प्रस्ताव नहीं मिला** |
| Missing fields | **नाम और फसल दर्ज करें** |
| Advice / Recommendation | **सलाह** |

### 2. Voice Announcements in Hindi (`speak_hindi`)
The `speak_hindi()` function uses the **Web Speech API** (`SpeechSynthesis`, `lang='hi-IN'`) to read predictions aloud. This means a farmer who cannot read can still receive the price forecast by simply pressing the predict button.

Key voice outputs:
```
"आपने गेहूं चुना है"          → Crop selection confirmed
"गेहूं का अनुमानित भाव 2750 रुपये है"  → Predicted price announced
"हमारी सलाह है रोकें (Hold)"   → SELL/HOLD recommendation spoken aloud
"आपका डेटा सेव हो गया है"     → Form submission confirmed
```

### 3. Hindi Recommendation Labels
The prediction output renders the SELL/HOLD recommendation in Hindi:

```
💡 सलाह: रोकें (Hold)    ← Price expected to rise, wait to sell
💡 सलाह: बेचें (Sell)    ← Price expected to fall, sell now
💡 सलाह: डाटा उपलब्ध नहीं है  ← Fallback when prediction fails
```

The **Noto Sans Devanagari** font is loaded via Google Fonts to ensure crisp Devanagari script rendering across all devices.

---

## 🚀 Setup & Running

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit Dashboard
```bash
cd "Crop price predictor"
streamlit run app.py
```

### 3. Run the FastAPI Backend
```bash
cd "Crop price predictor"
uvicorn main:app --reload
```

### 4. API Usage
```
GET /predict/{commodity}?oi_target=2700
```
**Example:**
```bash
curl http://localhost:8000/predict/Wheat?oi_target=2700
```
**Response:**
```json
{
  "commodity": "Wheat",
  "forecast": [
    {"date": "2025-01-08", "predicted_price": 2743.21},
    ...
  ],
  "avg_predicted_price": 2761.5,
  "recommendation": "HOLD",
  "confidence": "High"
}
```

---

## 📡 Data Sources

| Source | Purpose | Fallback |
|--------|---------|----------|
| [Agmarknet — data.gov.in](https://data.gov.in/resource/9ef842fd-5513-4ea2-941d-19433f74352d) | Live 30-day price ingestion | `dataset/price_data.csv` |
| `oi_data.csv` | Buyer/Seller Open Interest entries | — |

To use the live API, replace `YOUR_KEY` in `data_ingestion.py` with a valid `data.gov.in` API key.

---

## 🔮 Future Scope

- Multi-commodity support (Rice, Mustard, Onion)
- Weather and news sentiment as exogenous model inputs
- Android/iOS mobile app with vernacular voice alerts
- Federated learning for privacy-preserving on-device training
- MSP breach alerts to protect against distress sales

---

## 📦 Tech Stack

`Python 3.13` · `TensorFlow/Keras` · `Meta Prophet` · `FastAPI` · `Streamlit` · `Pandas` · `scikit-learn` · `Agmarknet API`

---

## 📄 License

This project is developed for academic purposes as part of a B.Tech Minor Project.