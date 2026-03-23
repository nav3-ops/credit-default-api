"""
Credit Default Prediction Microservice
Loads model.pkl trained in the notebook and exposes it via HTTP.
"""

from flask import Flask, request, jsonify
from functools import lru_cache
import numpy as np
import pickle
import os

app = Flask(__name__)


@lru_cache(maxsize=1)
def load_model():
    """Load model.pkl once and cache it — avoids reloading on every request."""
    with open('model.pkl', 'rb') as f:
        saved = pickle.load(f)
    print("Model loaded successfully.")
    return saved['model'], saved['features']


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/health', methods=['GET'])
def health():
    """Quick check that the service is up and the model is loaded."""
    try:
        load_model()
        return jsonify({"status": "ok", "model_loaded": True}), 200
    except Exception as e:
        return jsonify({"status": "error", "detail": str(e)}), 500


@app.route('/features', methods=['GET'])
def features():
    """Returns the list of input features the /predict endpoint expects."""
    _, feature_names = load_model()
    return jsonify({"features": feature_names, "count": len(feature_names)})


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict default probability for one customer.

    Input (JSON body):
    {
        "payment_ratio": 1.05,
        "balance_ratio": 0.18,
        "spend_last_month": -0.50,
        "delinquency_score": 0.5,
        "utilization_rate": 0.15,
        "avg_payment_3m": 0.80,
        "missed_payments": 0,
        "account_age_months": 96,
        "income_band": 4,
        "risk_flag": 0
    }

    Output (JSON):
    {
        "default_probability": 0.0821,
        "prediction": "no_default",
        "confidence": "high"
    }
    """
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    model, feature_names = load_model()

    # Check all features are present
    missing = [f for f in feature_names if f not in data]
    if missing:
        return jsonify({
            "error": "Missing features",
            "missing": missing,
            "tip": "Call GET /features for the full list"
        }), 422

    try:
        vec  = np.array([[data[f] for f in feature_names]])
        prob = float(model.predict_proba(vec)[0][1])

        label = 'default' if prob >= 0.5 else 'no_default'
        conf  = 'high'   if (prob < 0.2 or prob > 0.8) else \
                'medium' if (prob < 0.35 or prob > 0.65) else 'low'

        return jsonify({
            "default_probability": round(prob, 4),
            "prediction":  label,
            "confidence":  conf
        })

    except Exception as e:
        return jsonify({"error": "Prediction failed", "detail": str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    load_model()   # warm up — load the model before accepting requests
    app.run(host='0.0.0.0', port=port, debug=False)
