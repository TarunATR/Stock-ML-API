# ⚡ Stock ML API — FastAPI + AI Analysis

A production-style **REST API** that serves ML-powered stock predictions and AI-driven market analysis — built with FastAPI, scikit-learn, and Claude AI.

> **Final project in a 5-project Data Engineering & ML portfolio.** Demonstrates API development, ML model deployment, AI integration, and production-ready code patterns.

---

## 🚀 What It Does

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | API info and available endpoints |
| `/health` | GET | Health check + available models |
| `/predict` | POST | ML prediction: UP or DOWN tomorrow |
| `/analyze` | POST | AI-powered natural language analysis |
| `/summary/{ticker}` | GET | Live price + key metrics |
| `/docs` | GET | Interactive Swagger UI (auto-generated) |

---

## 🧠 Under The Hood

### ML Prediction (`/predict`)
- Loads a trained **Random Forest** model from Project 3
- Engineers 19 financial features from live Yahoo Finance data
- Returns direction prediction + confidence score

### AI Analysis (`/analyze`)
- Fetches live market data for any stock
- Builds a structured context with RSI, MAs, momentum, volatility
- Sends to **Claude AI** with a quant analyst system prompt
- Returns natural language insights grounded in real data

### Stock Summary (`/summary`)
- Live OHLCV data from Yahoo Finance
- Calculates MA7, MA30, RSI
- Returns a trend signal: BULLISH / BEARISH / OVERBOUGHT / OVERSOLD / NEUTRAL

---

## ⚙️ Quick Start

### 1. Clone & setup
```bash
git clone https://github.com/TarunATR/stock-ml-api.git
cd stock-ml-api
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Copy your trained models
Copy the `.pkl` files from `stock-ml-model/models/` into this project's `models/` folder:
```
models/
  model_AAPL.pkl
  scaler_AAPL.pkl
  features_AAPL.pkl
```

### 3. Start the API
```bash
uvicorn src.main:app --reload
```

### 4. Open the docs
Visit **http://localhost:8000/docs** — interactive Swagger UI where you can test every endpoint in the browser!

### 5. Test all endpoints
```bash
python test_api.py
```

---

## 📡 Example API Calls

### Predict stock direction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL"}'
```

Response:
```json
{
  "ticker": "AAPL",
  "latest_close": 263.23,
  "date": "2026-03-04",
  "prediction": "UP",
  "confidence": 61.5,
  "prob_up": 61.5,
  "prob_down": 38.5,
  "model_version": "random_forest_v1",
  "timestamp": "2026-03-04T14:30:00"
}
```

### AI stock analysis
```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"ticker": "TSLA", "question": "Is this stock overbought right now?"}'
```

### Quick summary
```bash
curl http://localhost:8000/summary/MSFT
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.11+ | Core language |
| FastAPI | REST API framework |
| uvicorn | ASGI server |
| Pydantic | Request/response validation |
| scikit-learn + joblib | ML model loading |
| yfinance | Live market data |
| httpx | Async HTTP client |
| Claude API | AI-powered analysis |

---

## 💡 Key Concepts Demonstrated

- **REST API Design** — clean endpoints, proper HTTP methods, status codes
- **ML Model Deployment** — loading and serving a trained model via API
- **AI Integration** — connecting an LLM to real-time financial data
- **Pydantic Validation** — typed request/response models
- **Async Python** — async/await for non-blocking API calls
- **Auto Documentation** — Swagger UI generated automatically by FastAPI
- **Error Handling** — proper HTTPException responses

---

## 🔮 Future Improvements

- [ ] Deploy to cloud (Railway, Render, or AWS)
- [ ] Add API key authentication
- [ ] Add Redis caching for predictions
- [ ] Add rate limiting
- [ ] Add more tickers and models
- [ ] Build a frontend dashboard on top of this API

---

## ⚠️ Disclaimer
For educational purposes only. Not financial advice.

---

## 📄 License
MIT License — free to use and modify.
