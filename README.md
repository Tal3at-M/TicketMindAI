# TicketMind AI — Intelligent Support Ticket Analysis

An Applied AI portfolio project for automated support-ticket intent classification using **PyTorch**, **FastAPI**, and a web interface trained on **Banking77**.

TicketMind AI analyzes a customer support message, predicts its primary intent alongside **Top-3 softmax probabilities**, measures inference **latency (`latency_ms`)**, and recommends whether the ticket can be accepted automatically or should receive human review.

## What Changed in This Build

- **Top-3 Softmax Predictions:** `src/inference.py` computes `torch.topk` over softmax probabilities (`top_predictions`) in addition to the top intent.
- **Latency Tracking:** `api/main.py` measures end-to-end request time with `time.perf_counter()` and returns `latency_ms`.
- **Interactive Triage UI:** Added one-click preset buttons (`Sample: Card declined`, `Sample: Transfer review`, `Sample: Ambiguous`), a `Clear` button, Top-3 breakdown rendering, and latency readout.
- **Environment & Visualization Readiness:** Completed local `.venv` dependencies (including `matplotlib` and `seaborn` for notebook plotting) and configured `.gitignore` to keep `.venv/` and `__pycache__/` out of Git.

## Screenshots

### Ticket Classification Interface

<img width="1852" height="1414" alt="ticketmind-ai" src="https://github.com/user-attachments/assets/0873ccc4-4244-4277-96b4-61c7363df789" />


### API Documentation

![API Documentation](screenshots/api-docs.png)

## Features

- **AI-powered classification:** Predicts one of 77 customer-support intent categories plus Top-3 softmax alternatives.
- **PyTorch model:** Uses trainable word embeddings, average pooling, and a neural-network classifier (`models/ticket_classifier.pt`, ~0.64 MB).
- **Machine learning baseline:** Compares the neural model with a TF-IDF + Logistic Regression baseline in notebooks.
- **Confidence-based routing:** Assigns `auto_accepted`, `needs_review`, or `manual_classification` based on confidence thresholds.
- **REST API & Latency:** Exposes `/health` and `/predict` via FastAPI with `latency_ms` timing.
- **Interactive web interface:** Submit support messages, load presets, clear inputs, and inspect Top-3 predictions and triage status.
- **Exploratory data analysis:** Investigates Banking77 distribution, class balance, and text characteristics.
- **Reusable inference pipeline:** Loads the local checkpoint and vocabularies without retraining.

## Technology Stack

| Category | Technologies |
| :--- | :--- |
| Language | Python |
| Machine learning | PyTorch, scikit-learn |
| Data processing | pandas, NumPy, SciPy |
| Visualization | Matplotlib, Seaborn |
| API | FastAPI, Uvicorn, Pydantic |
| Frontend | HTML, CSS, JavaScript |

## Architecture

Customer Support Message
          |
          v
    Web Interface
(HTML / CSS / JavaScript)
          |
       HTTP POST
          |
          v
   FastAPI Backend
     /predict
          |
          v
  Text Preprocessing
          |
          v
PyTorch Ticket Classifier
+-----------------------+
| Word Embeddings       |
| Average Pooling       |
| Neural Classifier     |
+-----------------------+
          |
          v
Top-3 Softmax + Confidence
          |
          v
Review Status + latency_ms

The model checkpoint (`models/ticket_classifier.pt`), `word_to_id.json`, and `id_to_label.json` are stored locally in the repository.

## Machine Learning Approach

### Dataset

The project uses the **Banking77** dataset (PolyAI):

| Dataset property | Value |
| :--- | :--- |
| Training examples | 10,003 |
| Official test examples | 3,080 |
| Intent categories | 77 |
| Input | Customer message text |
| Target | Intent category |

### Confidence-Based Review Routing

| Confidence | Status | Meaning |
| :--- | :--- | :--- |
| 85% or higher | `auto_accepted` | Eligible for automatic acceptance |
| 60% to below 85% | `needs_review` | Send for human review |
| Below 60% | `manual_classification` | Require manual classification |

These thresholds are illustrative project defaults and should be validated against domain costs before production use.

## Project Structure

TicketMindAI/
├── api/
│   └── main.py
├── data/
│   └── raw/
│       └── banking77/
│           ├── train.csv
│           └── test.csv
├── frontend/
│   ├── app.js
│   ├── index.html
│   └── style.css
├── models/
│   ├── id_to_label.json
│   ├── ticket_classifier.pt
│   └── word_to_id.json
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_pytorch.ipynb
├── screenshots/
│   ├── api-docs.png
│   └── ticketmind-ai.png
├── src/
│   ├── inference.py
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   ├── preprocessing/
│   └── training/
├── .gitignore
├── README.md
└── requirements.txt

## Setup & Run Locally

1. Create and activate `.venv` (Windows PowerShell):
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
2. Start the FastAPI backend (Port 8000):
   .\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
3. Start the frontend server (Port 5500):
   .\.venv\Scripts\python.exe -m http.server 5500 --directory frontend
   Open `http://127.0.0.1:5500` in your browser.

## API Usage

### Health Check

GET /health

### Predict Ticket Intent

POST /predict
Content-Type: application/json

Example request:

{
  "text": "My bank card is not working and got declined at the ATM"
}

Example response:

{
  "intent": "declined_cash_withdrawal",
  "confidence": 0.9711,
  "top_predictions": [
    { "intent": "declined_cash_withdrawal", "confidence": 0.9711 },
    { "intent": "card_not_working", "confidence": 0.0212 },
    { "intent": "declined_card_payment", "confidence": 0.0048 }
  ],
  "review_status": "auto_accepted",
  "latency_ms": 14.8
}

## Responsible Use

TicketMind AI is a portfolio and learning project. Predictions and confidence-based routing should be reviewed before any real customer-service automation.

## Acknowledgements

- **Banking77** dataset by PolyAI
- **PyTorch**, **scikit-learn**, **FastAPI**, **Uvicorn**, **Pydantic**, **pandas**, **NumPy**, **Matplotlib**, and **Seaborn**
