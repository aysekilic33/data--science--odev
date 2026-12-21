import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

import preprocessing  # noqa: F401  joblib, pipeline içindeki fonksiyonu buradan yükler

BASE = Path(__file__).resolve().parent
model = joblib.load(BASE / "model.joblib")
config = json.loads((BASE / "config.json").read_text())
THRESHOLD = float(os.environ.get("THRESHOLD", config["threshold"]))
LOG_FILE = Path(os.environ.get("LOG_FILE", "/logs/predictions.jsonl"))
REQUIRED = config["input_columns"]

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify(status="ok", model=config["model"], threshold=THRESHOLD)


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify(error="JSON gövde bekleniyor"), 400
    rows = payload if isinstance(payload, list) else [payload]
    missing = sorted({c for r in rows for c in REQUIRED if c not in r})
    if missing:
        return jsonify(error="eksik alan", fields=missing), 400

    proba = model.predict_proba(pd.DataFrame(rows)[REQUIRED])[:, 1]
    results = [{"subscribe": bool(p >= THRESHOLD), "probability": round(float(p), 4)} for p in proba]

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a") as f:
        for r, res in zip(rows, results):
            f.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "input": r, **res}) + "\n")

    return jsonify(results if isinstance(payload, list) else results[0])


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
