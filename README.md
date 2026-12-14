# EmotiQ
### An LLM-Powered Emotion Intelligence System

A two-stage emotion analysis system that classifies the emotion in an English sentence and generates a contextual interpretation with an empathetic response.

---

## Architecture

```
Input Text
    │
    ▼
┌─────────────────────────────────────────────┐
│  Fine-Tuned DistilBERT (Encoder)            │
│  distilbert-base-uncased + classification   │
│  head (768 → 6 logits)                      │
│                                             │
│  → Predicted emotion  (authoritative)       │
│  → Confidence score   (authoritative)       │
└─────────────────────────────────────────────┘
    │   text + emotion + confidence
    ▼
┌─────────────────────────────────────────────┐
│  Qwen2.5-1.5B-Instruct (Decoder)            │
│  Pretrained instruction-following LLM       │
│  Used as-is — NOT fine-tuned                │
│                                             │
│  → Contextual interpretation                │
│  → Why this text conveys this emotion       │
│  → Empathetic natural-language response     │
└─────────────────────────────────────────────┘
    │
    ▼
Structured JSON output
```

**The two models are independent.** The classifier's label and confidence are never modified by the LLM.

---

## Emotion Classes

| Label | Emotion  |
|-------|----------|
| 0     | Sadness  |
| 1     | Joy      |
| 2     | Love     |
| 3     | Anger    |
| 4     | Fear     |
| 5     | Surprise |

---

## Example Output

```json
{
  "input_text": "I just got promoted at work and I'm thrilled!",
  "predicted_emotion": "joy",
  "confidence": 0.9984,
  "all_probabilities": {
    "sadness": 0.0001, "joy": 0.9984, "love": 0.0002,
    "anger": 0.0001, "fear": 0.0001, "surprise": 0.0011
  },
  "interpretation": "The person has just received very exciting career news and is experiencing a moment of intense happiness and pride.",
  "explanation": "The word 'thrilled' combined with the achievement context strongly signals the joy emotion, as it describes an elevated state of happiness from a positive life event.",
  "empathetic_response": "That's absolutely wonderful news — congratulations on your promotion! You clearly worked hard for this, and you deserve to celebrate. Wishing you continued success in your new role."
}
```

---

## Project Structure

```
EmotiQ/
│
├── emotion_classification_finetuning.ipynb   # Phase 1: DistilBERT fine-tuning
├── emotion_llm_pipeline.ipynb                # Phase 2: Full pipeline
├── inference.py                              # CLI entry point
├── requirements.txt
├── .gitignore
├── .env.example
├── README.md
│
└── src/
    ├── __init__.py
    ├── encoder.py          # EmotionClassifier — wraps fine-tuned DistilBERT
    ├── decoder.py          # EmotionInterpreter — wraps Qwen2.5-1.5B-Instruct
    ├── pipeline.py         # EmotionIntelligencePipeline — orchestrates both
    └── prompt_builder.py   # Builds structured prompts for the decoder
```

> **Note:** `saved_model/` is not committed to Git (it contains 255 MB of model weights). Generate it by running `emotion_classification_finetuning.ipynb`.

---

## Setup

### Option 1: Google Colab (recommended)

1. Upload the entire repository to your Google Drive or clone it in Colab.
2. Enable GPU: **Runtime → Change runtime type → T4 GPU → Save**.
3. Run `emotion_classification_finetuning.ipynb` end to end first.
4. Then run `emotion_llm_pipeline.ipynb`.

### Option 2: Local (requires CUDA GPU)

```bash
git clone https://github.com/YOUR_USERNAME/EmotiQ
cd EmotiQ

pip install -r requirements.txt

# Step 1: Fine-tune DistilBERT (produces ./saved_model/)
jupyter notebook emotion_classification_finetuning.ipynb

# Step 2: Run the full pipeline notebook
jupyter notebook emotion_llm_pipeline.ipynb
```

---

## CLI Usage

After running the fine-tuning notebook to produce `./saved_model/`:

```bash
# Full pipeline (encoder + LLM)
python inference.py "I just got promoted and I'm thrilled!"

# Encoder only (no LLM — faster)
python inference.py --encoder-only "I'm so scared right now."

# Process a file (one sentence per line)
python inference.py --file sentences.txt

# Save results to JSON
python inference.py --output results.json "I can't stop crying."

# Disable 4-bit quantization (use fp16)
python inference.py --no-4bit "How dare you!"
```

---

## Models

### Encoder — Fine-Tuned DistilBERT

| Property | Value |
|----------|-------|
| Base model | `distilbert-base-uncased` |
| Task | 6-class emotion classification |
| Dataset | `dair-ai/emotion` (16,000 train / 2,000 val / 2,000 test) |
| Parameters | 66.9M |
| Training | 3 epochs, lr=2e-5, batch=16, AdamW, fp16 |
| Test accuracy | **92.30%** |
| Test macro F1 | **0.8720** |
| Test weighted F1 | **0.9227** |

### Decoder — Qwen2.5-1.5B-Instruct

| Property | Value |
|----------|-------|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Parameters | 1.5B |
| Fine-tuned | **No** — used as pretrained instruction-following model |
| License | Apache 2.0 |
| Quantization | 4-bit (via bitsandbytes) |
| GPU memory | ~1.5 GB (4-bit) |

> The decoder LLM was **not fine-tuned**. It is used purely as a pretrained model, with prompt engineering to produce structured JSON output. Fine-tuning the decoder would require a labelled dataset of (text, emotion, expected_response) pairs, which does not exist here.

---

## Training Results

### DistilBERT Fine-Tuning

| Epoch | Val Loss | Val Accuracy | Val Macro F1 |
|-------|----------|-------------|--------------|
| 1 | 0.1828 | 92.70% | 0.9015 |
| 2 | 0.1601 | 94.00% | 0.9152 |
| 3 | 0.1516 | 93.95% | **0.9166** ← best |

### Baseline Comparison

| Model | Accuracy | Macro F1 | Weighted F1 |
|-------|----------|----------|-------------|
| TF-IDF + Logistic Regression | 88.65% | 0.8288 | 0.8826 |
| **Fine-Tuned DistilBERT** | **92.30%** | **0.8720** | **0.9227** |

### Per-Class F1

| Emotion | Baseline F1 | DistilBERT F1 | Improvement |
|---------|------------|---------------|-------------|
| Sadness | 0.9288 | 0.9658 | +0.0370 |
| Joy | 0.9091 | 0.9452 | +0.0362 |
| Love | 0.7279 | 0.8202 | +0.0923 |
| Anger | 0.8669 | 0.9222 | +0.0553 |
| Fear | 0.8736 | 0.8802 | +0.0066 |
| Surprise | 0.6667 | 0.6984 | +0.0317 |

Love and Anger show the largest improvements — both benefit significantly from DistilBERT's understanding of context and word order.

---

## Hardware Requirements

| Scenario | GPU Memory Required |
|----------|-------------------|
| Encoder only | ~0.5 GB |
| Encoder + Decoder (4-bit) | ~2.0 GB |
| Encoder + Decoder (fp16) | ~3.5 GB |
| Fine-tuning DistilBERT | ~2 GB |

All scenarios fit on a free Google Colab T4 GPU (14.56 GB VRAM).

---

## Known Limitations

- **Surprise class** is the hardest (only 3.6% of training data, F1=0.70). The model often confuses it with Joy.
- **LLM response variability** — the decoder uses greedy decoding for determinism, but responses may vary slightly with different model versions.
- **Short sentences** can cause low classifier confidence (< 0.6) since there is less context to work with.
- **Irony and sarcasm** are not handled well by either model.
- The LLM interpretation is based only on the text and the classifier's label — it has no access to training data or any external knowledge beyond its pretraining.

---

## Concepts Demonstrated

- Transformer fine-tuning (DistilBERT, encoder-only)
- Transfer learning and classification heads
- Tokenization, attention masks, sequence truncation
- Hugging Face Trainer API with custom metrics
- Encoder-decoder architecture separation
- Decoder-only LLM integration (Qwen2.5)
- Prompt engineering for structured JSON output
- 4-bit quantization (bitsandbytes / QLoRA config)
- Modular ML system design
- End-to-end model orchestration

---

## License

The code in this repository is for educational and portfolio purposes.

- DistilBERT: Apache 2.0
- Qwen2.5-1.5B-Instruct: Apache 2.0
- dair-ai/emotion dataset: MIT
