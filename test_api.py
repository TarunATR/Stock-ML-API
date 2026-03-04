"""
API Test Script
================
Tests all endpoints of the Stock ML API.
Run this while the API is running (uvicorn src.main:app --reload)

Usage:
    python test_api.py
"""

import httpx
import json

BASE = "http://localhost:8000"

def print_response(name: str, response):
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(json.dumps(response.json(), indent=2))

def run_tests():
    print("🧪 Testing Stock ML API...\n")

    # 1. Root
    r = httpx.get(f"{BASE}/")
    print_response("GET / — API Info", r)

    # 2. Health
    r = httpx.get(f"{BASE}/health")
    print_response("GET /health", r)

    # 3. Summary
    r = httpx.get(f"{BASE}/summary/AAPL")
    print_response("GET /summary/AAPL", r)

    # 4. Predict (requires trained model in models/)
    r = httpx.post(f"{BASE}/predict", json={"ticker": "AAPL"})
    print_response("POST /predict — AAPL", r)

    # 5. AI Analysis
    r = httpx.post(f"{BASE}/analyze", json={
        "ticker":   "AAPL",
        "question": "Is this stock in a bullish or bearish trend right now?"
    }, timeout=30.0)
    print_response("POST /analyze — AI Analysis", r)

    print("\n✅ All tests complete!")
    print("📖 Visit http://localhost:8000/docs for interactive API docs")

if __name__ == "__main__":
    run_tests()
