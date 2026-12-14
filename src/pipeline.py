"""
pipeline.py
-----------
Orchestrates the full Encoder → Decoder pipeline.

Flow:
    text
      → EmotionClassifier (DistilBERT)  → emotion + confidence
      → EmotionInterpreter (Qwen LLM)   → interpretation + explanation + response
      → structured final output dict

The two models remain completely independent. The classifier's label and
confidence are never modified by the LLM.
"""

import logging
from src.encoder import EmotionClassifier
from src.decoder import EmotionInterpreter


logger = logging.getLogger(__name__)


class EmotionIntelligencePipeline:
    """
    Full end-to-end emotion intelligence pipeline.

    Parameters
    ----------
    model_dir : str
        Directory containing the saved fine-tuned DistilBERT model.
    decoder_model : str
        Hugging Face model ID for the decoder LLM.
    device : str | None
        "cuda", "cpu", or None (auto-detect).
    load_in_4bit : bool | None
        4-bit quantization for the decoder. Auto-detected if None.
    verbose : bool
        Print intermediate outputs for debugging.
    """

    def __init__(
        self,
        model_dir: str = "./saved_model",
        decoder_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str = None,
        load_in_4bit: bool = None,
        verbose: bool = False,
    ):
        self.verbose = verbose

        if verbose:
            logging.basicConfig(level=logging.INFO)

        print("Loading encoder (DistilBERT)...")
        self.classifier = EmotionClassifier(model_dir=model_dir, device=device)
        print("  Encoder ready.")

        print(f"Loading decoder ({decoder_model})...")
        self.interpreter = EmotionInterpreter(
            model_name=decoder_model,
            device=device,
            load_in_4bit=load_in_4bit,
        )
        print("  Decoder ready.")
        print("Pipeline initialised.\n")

    def run(self, text: str) -> dict:
        """
        Run the full pipeline on a single text input.

        Parameters
        ----------
        text : str
            Any English sentence or short paragraph.

        Returns
        -------
        dict with keys:
            input_text          : original text
            predicted_emotion   : from DistilBERT (authoritative)
            confidence          : from DistilBERT (authoritative)
            all_probabilities   : per-class softmax probabilities
            interpretation      : from LLM
            explanation         : from LLM
            empathetic_response : from LLM
            parse_success       : whether LLM output parsed as valid JSON
            raw_llm_output      : raw LLM string (for debugging)
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input must be a non-empty string.")

        # --- Step 1: Classifier ---
        classifier_output = self.classifier.predict(text)

        if self.verbose:
            print(f"[Encoder] emotion={classifier_output['predicted_emotion']}, "
                  f"conf={classifier_output['confidence']}")

        # --- Step 2: Decoder ---
        decoder_output = self.interpreter.generate(
            text=classifier_output["input_text"],
            emotion=classifier_output["predicted_emotion"],
            confidence=classifier_output["confidence"],
        )

        if self.verbose:
            print(f"[Decoder] parse_success={decoder_output['parse_success']}")

        # --- Step 3: Merge (classifier values are immutable) ---
        return {
            "input_text": classifier_output["input_text"],
            "predicted_emotion": classifier_output["predicted_emotion"],
            "confidence": classifier_output["confidence"],
            "all_probabilities": classifier_output["all_probabilities"],
            "interpretation": decoder_output["interpretation"],
            "explanation": decoder_output["explanation"],
            "empathetic_response": decoder_output["empathetic_response"],
            "parse_success": decoder_output["parse_success"],
            "raw_llm_output": decoder_output["raw_llm_output"],
        }

    def run_batch(self, texts: list[str]) -> list[dict]:
        """
        Run the pipeline on a list of texts.

        Parameters
        ----------
        texts : list of str

        Returns
        -------
        list of result dicts (same structure as run())
        Each failed input is returned with an "error" key instead.
        """
        results = []
        for i, text in enumerate(texts):
            try:
                result = self.run(text)
                results.append(result)
            except Exception as e:
                logger.error(f"Pipeline failed on input {i}: {e}")
                results.append({"input_text": text, "error": str(e)})
        return results
