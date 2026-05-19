from flask import Flask, request, jsonify, send_from_directory
import onnxruntime as ort
import numpy as np
from transformers import AutoTokenizer

app = Flask(__name__, static_folder="static")
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
session = ort.InferenceSession("moderation.onnx")

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/moderate", methods=["POST"])
def moderate():
    text = request.json.get("text", "")
    if not text.strip():
        return jsonify({"error": "No text provided"}), 400

    inputs = tokenizer(
        text, return_tensors="np",
        truncation=True, padding="max_length", max_length=128
    )
    logits = session.run(None, {
        "input_ids":      inputs["input_ids"].astype(np.int64),
        "attention_mask": inputs["attention_mask"].astype(np.int64)
    })[0]

    exp_logits = np.exp(logits[0])
    probs = exp_logits / np.sum(exp_logits)
    label = int(np.argmax(probs))
    confidence = float(probs[label])

    return jsonify({
        "toxic": bool(label),
        "confidence": round(confidence * 100, 1),
        "safe_score": round(float(probs[0]) * 100, 1),
        "toxic_score": round(float(probs[1]) * 100, 1)
    })

if __name__ == "__main__":
    app.run(debug=True)