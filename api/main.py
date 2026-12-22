import time
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.inference import TicketIntentPredictor

app = FastAPI(
    title="TicketMind AI",
    description="Customer support ticket intent classification API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

predictor = TicketIntentPredictor()


class TicketRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=5000,
        description="Customer support ticket text",
    )


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict_ticket(request: TicketRequest):
    start = time.perf_counter()
    result = predictor.predict(request.text, top_k=3)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    confidence = result["confidence"]
    if confidence >= 0.85:
        review_status = "auto_accepted"
    elif confidence >= 0.60:
        review_status = "needs_review"
    else:
        review_status = "manual_classification"

    return {
        **result,
        "review_status": review_status,
        "latency_ms": latency_ms,
    }
