"""
Stock ML API — FastAPI Application
====================================
A REST API that serves ML-powered stock predictions and
AI-driven market analysis using natural language.

Endpoints:
    GET  /                          - API info
    GET  /health                    - Health check
    POST /predict                   - Predict stock direction
    POST /analyze                   - AI-powered stock analysis
    GET  /summary/{ticker}          - Quick stock summary
    GET  /docs                      - Auto-generated API docs (Swagger UI)

Usage:
    uvicorn src.main:app --reload
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import yfinance as yf
import pandas as pd
import numpy as np
import joblib
import os
import httpx
import json
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# ── App Setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="📈 Stock ML API",
    description="""
A REST API for **ML-powered stock predictions** and **AI-driven market analysis**.

## Features
- 🤖 **ML Predictions** — Random Forest model predicts UP/DOWN direction
- 🧠 **AI Analysis** — Natural language stock analysis powered by Claude AI
- 📊 **Stock Summaries** — Live price data with key metrics
- ⚡ **Fast** — Sub-second predictions on cached models

## Built With
Python · FastAPI · scikit-learn · yfinance · Anthropic Claude API
    """,
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = "models"

# ── Request / Response Models ─────────────────────────────────────────────────
class PredictRequest(BaseModel):
    ticker: str = Field(..., example="AAPL", description="Stock ticker symbol")

class AnalyzeRequest(BaseModel):
    ticker:   str = Field(..., example="AAPL",               description="Stock ticker symbol")
    question: str = Field(..., example="Is this stock in a bullish trend?",
                          description="Natural language question about the stock")

class PredictResponse(BaseModel):
    ticker:        str
    latest_close:  float
    date:          str
    prediction:    str
    confidence:    float
    prob_up:       float
    prob_down:     float
    model_version: str
    timestamp:     str

class AnalyzeResponse(BaseModel):
    ticker:    str
    question:  str
    analysis:  str
    timestamp: str

class SummaryResponse(BaseModel):
    ticker:          str
    latest_close:    float
    daily_return:    float
    weekly_return:   float
    monthly_return:  float
    ma_7:            float
    ma_30:           float
    rsi:             float
    trend:           str
    timestamp:       str


# ── Helper: Feature Engineering ───────────────────────────────────────────────
def engineer_features(ticker: str, feature_cols: list) -> tuple:
    df = yf.download(ticker, period="3mo", auto_adjust=True, progress=False)
    df.reset_index(inplace=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]
    df.rename(columns={"Date": "date", "Open": "open", "High": "high",
                        "Low": "low", "Close": "close", "Volume": "volume"}, inplace=True)

    df["daily_return"]    = df["close"].pct_change()
    df["price_range"]     = (df["high"] - df["low"]) / df["close"]
    df["gap"]             = (df["open"] - df["close"].shift(1)) / df["close"].shift(1)
    for w in [5, 10, 20, 50]:
        df[f"ma_{w}"] = df["close"].rolling(w).mean()
    df["price_vs_ma5"]    = (df["close"] - df["ma_5"])  / df["ma_5"]
    df["price_vs_ma20"]   = (df["close"] - df["ma_20"]) / df["ma_20"]
    df["price_vs_ma50"]   = (df["close"] - df["ma_50"]) / df["ma_50"]
    df["ma5_vs_ma20"]     = (df["ma_5"]  - df["ma_20"]) / df["ma_20"]
    df["momentum_5"]      = df["close"].pct_change(5)
    df["momentum_10"]     = df["close"].pct_change(10)
    df["momentum_20"]     = df["close"].pct_change(20)
    df["volatility_5"]    = df["daily_return"].rolling(5).std()
    df["volatility_20"]   = df["daily_return"].rolling(20).std()
    df["volume_ma_10"]    = df["volume"].rolling(10).mean()
    df["volume_ratio"]    = df["volume"] / df["volume_ma_10"]
    df["volume_momentum"] = df["volume"].pct_change(5)
    delta                 = df["close"].diff()
    gain                  = delta.clip(lower=0).rolling(14).mean()
    loss                  = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"]             = 100 - (100 / (1 + gain / loss))
    for lag in [1, 2, 3, 5]:
        df[f"return_lag_{lag}"] = df["daily_return"].shift(lag)

    df.dropna(inplace=True)
    latest_row   = df[feature_cols].iloc[[-1]]
    latest_close = float(df["close"].iloc[-1])
    latest_date  = str(df["date"].iloc[-1])[:10]
    return latest_row, latest_close, latest_date, df


# ── Helper: Build Stock Context for AI ───────────────────────────────────────
def build_stock_context(ticker: str, df: pd.DataFrame) -> str:
    latest = df.iloc[-1]
    week_return  = float(df["close"].pct_change(5).iloc[-1]  * 100)
    month_return = float(df["close"].pct_change(20).iloc[-1] * 100)

    return f"""
Stock: {ticker}
Date: {str(latest['date'])[:10]}
Latest Close: ${float(latest['close']):.2f}
Daily Return: {float(latest['daily_return'])*100:.2f}%
Weekly Return: {week_return:.2f}%
Monthly Return: {month_return:.2f}%
7-Day MA: ${float(latest['ma_5']):.2f}
20-Day MA: ${float(latest['ma_20']):.2f}
RSI (14): {float(latest['rsi']):.1f}
Volatility (5d): {float(latest['volatility_5'])*100:.2f}%
Volume Ratio: {float(latest['volume_ratio']):.2f}x avg
Price vs 20d MA: {float(latest['price_vs_ma20'])*100:.2f}%
Momentum (5d): {float(latest['momentum_5'])*100:.2f}%
Momentum (20d): {float(latest['momentum_20'])*100:.2f}%
""".strip()


# ── ENDPOINTS ─────────────────────────────────────────────────────────────────

@app.get("/", tags=["General"])
async def root():
    return {
        "name":        "Stock ML API",
        "version":     "1.0.0",
        "description": "ML-powered stock predictions + AI analysis",
        "docs":        "/docs",
        "endpoints": {
            "predict": "POST /predict",
            "analyze": "POST /analyze",
            "summary": "GET /summary/{ticker}",
            "health":  "GET /health"
        }
    }


@app.get("/health", tags=["General"])
async def health():
    models_available = [
        f.replace("model_", "").replace(".pkl", "")
        for f in os.listdir(MODEL_DIR)
        if f.startswith("model_") and f.endswith(".pkl")
    ] if os.path.exists(MODEL_DIR) else []

    return {
        "status":           "healthy",
        "models_available": models_available,
        "timestamp":        datetime.now().isoformat()
    }


@app.post("/predict", response_model=PredictResponse, tags=["ML Prediction"])
async def predict(request: PredictRequest):
    """
    Predict whether a stock's price will go UP or DOWN tomorrow.
    Requires a trained model — run train_model.py from stock-ml-model first
    and copy the .pkl files into the models/ folder.
    """
    ticker = request.ticker.upper()
    model_path = f"{MODEL_DIR}/model_{ticker}.pkl"

    if not os.path.exists(model_path):
        raise HTTPException(
            status_code=404,
            detail=f"No trained model found for {ticker}. Available models are in /health."
        )

    try:
        model    = joblib.load(f"{MODEL_DIR}/model_{ticker}.pkl")
        scaler   = joblib.load(f"{MODEL_DIR}/scaler_{ticker}.pkl")
        features = joblib.load(f"{MODEL_DIR}/features_{ticker}.pkl")

        X, latest_close, latest_date, _ = engineer_features(ticker, features)
        X_scaled    = scaler.transform(X)
        prediction  = int(model.predict(X_scaled)[0])
        proba       = model.predict_proba(X_scaled)[0]

        return PredictResponse(
            ticker        = ticker,
            latest_close  = round(latest_close, 2),
            date          = latest_date,
            prediction    = "UP" if prediction == 1 else "DOWN",
            confidence    = round(float(proba[prediction]) * 100, 2),
            prob_up       = round(float(proba[1]) * 100, 2),
            prob_down     = round(float(proba[0]) * 100, 2),
            model_version = "random_forest_v1",
            timestamp     = datetime.now().isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze", response_model=AnalyzeResponse, tags=["AI Analysis"])
async def analyze(request: AnalyzeRequest):
    """
    Ask any natural language question about a stock.
    Powered by Claude AI — answers using real live market data.

    Example questions:
    - "Is this stock in a bullish or bearish trend?"
    - "Should I be concerned about the volatility?"
    - "What does the RSI tell us about this stock right now?"
    """
    ticker = request.ticker.upper()

    try:
        # Get live data
        _, _, _, df = engineer_features(ticker, [
            "daily_return", "price_range", "gap", "price_vs_ma5",
            "price_vs_ma20", "price_vs_ma50", "ma5_vs_ma20",
            "momentum_5", "momentum_10", "momentum_20",
            "volatility_5", "volatility_20", "volume_ratio",
            "volume_momentum", "rsi", "return_lag_1",
            "return_lag_2", "return_lag_3", "return_lag_5"
        ])

        stock_context = build_stock_context(ticker, df)

        # Call Claude API
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={"Content-Type": "application/json"},
                json={
                    "model":      "claude-sonnet-4-20250514",
                    "max_tokens": 1000,
                    "system": """You are a professional quantitative analyst and financial data scientist.
You analyze stocks using technical indicators and provide clear, concise, data-driven insights.
Always base your analysis strictly on the data provided. Be specific with numbers.
Keep responses under 200 words. End with one clear takeaway.""",
                    "messages": [{
                        "role":    "user",
                        "content": f"Here is the current market data for {ticker}:\n\n{stock_context}\n\nQuestion: {request.question}"
                    }]
                },
                timeout=30.0
            )

        if response.status_code != 200:
            raise HTTPException(status_code=502, detail="AI service unavailable")

        analysis = response.json()["content"][0]["text"]

        return AnalyzeResponse(
            ticker    = ticker,
            question  = request.question,
            analysis  = analysis,
            timestamp = datetime.now().isoformat()
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/summary/{ticker}", response_model=SummaryResponse, tags=["Market Data"])
async def summary(ticker: str):
    """Get a quick market summary for any stock with key metrics."""
    ticker = ticker.upper()
    try:
        df = yf.download(ticker, period="3mo", auto_adjust=True, progress=False)
        df.reset_index(inplace=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] for col in df.columns]
        df.rename(columns={"Date": "date", "Open": "open", "High": "high",
                            "Low": "low", "Close": "close", "Volume": "volume"}, inplace=True)

        df["daily_return"] = df["close"].pct_change()
        df["ma_7"]         = df["close"].rolling(7).mean()
        df["ma_30"]        = df["close"].rolling(30).mean()
        delta              = df["close"].diff()
        gain               = delta.clip(lower=0).rolling(14).mean()
        loss               = (-delta.clip(upper=0)).rolling(14).mean()
        df["rsi"]          = 100 - (100 / (1 + gain / loss))
        df.dropna(inplace=True)

        latest       = df.iloc[-1]
        close        = float(latest["close"])
        ma30         = float(latest["ma_30"])
        rsi          = float(latest["rsi"])
        week_return  = float(df["close"].pct_change(5).iloc[-1]  * 100)
        month_return = float(df["close"].pct_change(20).iloc[-1] * 100)

        if close > ma30 and rsi < 70:
            trend = "BULLISH"
        elif close < ma30 and rsi > 30:
            trend = "BEARISH"
        elif rsi >= 70:
            trend = "OVERBOUGHT"
        elif rsi <= 30:
            trend = "OVERSOLD"
        else:
            trend = "NEUTRAL"

        return SummaryResponse(
            ticker         = ticker,
            latest_close   = round(close, 2),
            daily_return   = round(float(latest["daily_return"]) * 100, 2),
            weekly_return  = round(week_return, 2),
            monthly_return = round(month_return, 2),
            ma_7           = round(float(latest["ma_7"]), 2),
            ma_30          = round(ma30, 2),
            rsi            = round(rsi, 2),
            trend          = trend,
            timestamp      = datetime.now().isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
