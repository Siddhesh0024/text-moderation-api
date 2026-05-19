# Content Moderation API

A lightweight REST API for text toxicity detection using a fine-tuned DistilBERT ONNX model.

## Stack
- **Backend:** Flask
- **Model:** DistilBERT (ONNX Runtime)
- **Tokenizer:** HuggingFace Transformers

## Setup

```bash
pip install flask onnxruntime transformers numpy
python app.py
```

## API

**POST** `/moderate`

```json
{ "text": "your text here" }
```

**Response**
```json
{
  "toxic": false,
  "confidence": 97.3,
  "safe_score": 97.3,
  "toxic_score": 2.7
}
```

## Project Structure
```
├── app.py
├── moderation.onnx
└── static/
    └── index.html
```