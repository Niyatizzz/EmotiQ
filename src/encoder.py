"""
encoder.py
----------
Wraps the fine-tuned DistilBERT emotion classifier.

Loads the saved model from disk and exposes a single method:
    predict(text) -> dict

The classifier is the authoritative source of the emotion label and
confidence score. Nothing downstream is allowed to override these values.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


LABEL_NAMES = ["sadness", "joy", "love", "anger", "fear", "surprise"]
MAX_LENGTH = 128


class EmotionClassifier:
    """
    Loads a fine-tuned DistilBERT model and predicts the emotion in a text.

    Parameters
    ----------
    model_dir : str
        Path to the directory containing the saved model and tokenizer.
    device : str | None
        "cuda", "cpu", or None (auto-detect).
    """

    def __init__(self, model_dir: str = "./saved_model", device: str = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.label_names = LABEL_NAMES

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str) -> dict:
        """
        Classify the emotion in `text`.

        Returns
        -------
        dict with keys:
            input_text        : original text
            predicted_emotion : one of the six emotion labels
            confidence        : softmax probability of the top class (float 0-1)
            all_probabilities : dict mapping each emotion to its probability
        """
        if not text or not text.strip():
            raise ValueError("Input text must be a non-empty string.")

        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = torch.nn.functional.softmax(logits, dim=-1)[0]
        pred_idx = torch.argmax(probs).item()

        return {
            "input_text": text,
            "predicted_emotion": self.label_names[pred_idx],
            "confidence": round(probs[pred_idx].item(), 4),
            "all_probabilities": {
                name: round(probs[i].item(), 4)
                for i, name in enumerate(self.label_names)
            },
        }
