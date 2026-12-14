"""
decoder.py
----------
Wraps a pretrained decoder-only LLM (Qwen2.5-1.5B-Instruct) for emotion
interpretation.

The LLM is used ONLY as a pretrained model — it is NOT fine-tuned.
It receives a structured prompt containing the original text, the
classifier's predicted emotion, and confidence score, then generates
a contextual interpretation, explanation, and empathetic response.

The LLM never overrides the classifier's label or confidence score.
"""

import json
import re
import logging

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.prompt_builder import build_prompt


logger = logging.getLogger(__name__)

# Default decoder model — Apache 2.0 license, no gating, runs on T4 GPU
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# Fallback response used when JSON parsing fails after all attempts
FALLBACK_RESPONSE = {
    "interpretation": "The person is expressing a strong emotion in their message.",
    "explanation": "The text contains language and sentiment consistent with the detected emotion.",
    "empathetic_response": (
        "Thank you for sharing that. Your feelings are valid, and it's "
        "important to acknowledge them. I hope things get better for you."
    ),
}


class EmotionInterpreter:
    """
    Loads a pretrained decoder-only LLM and generates interpretations of
    detected emotions.

    Parameters
    ----------
    model_name : str
        Hugging Face model ID. Defaults to Qwen2.5-1.5B-Instruct.
    device : str | None
        "cuda", "cpu", or None (auto-detect).
    load_in_4bit : bool
        Whether to load the model in 4-bit quantization (requires
        bitsandbytes). Saves GPU memory. Default True when CUDA available.
    max_new_tokens : int
        Maximum tokens the LLM generates per response. Default 512.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = None,
        load_in_4bit: bool = None,
        max_new_tokens: int = 512,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens

        # Decide quantization
        if load_in_4bit is None:
            load_in_4bit = torch.cuda.is_available()
        self.load_in_4bit = load_in_4bit

        self._load_model()

    def _load_model(self):
        """Load tokenizer and model from Hugging Face."""
        logger.info(f"Loading decoder: {self.model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )

        # Ensure pad token is set (Qwen uses eos as pad)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load with 4-bit quantization if available
        if self.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig

                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    quantization_config=bnb_config,
                    device_map="auto",
                    trust_remote_code=True,
                )
                logger.info("Loaded in 4-bit quantization.")
            except (ImportError, Exception) as e:
                logger.warning(
                    f"4-bit quantization failed ({e}). Falling back to fp16."
                )
                self._load_fp16()
        else:
            self._load_fp16()

        self.model.eval()

    def _load_fp16(self):
        """Load model in fp16 (or fp32 on CPU)."""
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True,
        )
        if self.device != "cuda":
            self.model.to(self.device)
        logger.info(f"Loaded in {dtype}.")

    def generate(self, text: str, emotion: str, confidence: float) -> dict:
        """
        Generate a contextual interpretation, explanation, and empathetic
        response for the given text and emotion.

        Parameters
        ----------
        text       : original input text
        emotion    : predicted emotion label from the classifier
        confidence : confidence score from the classifier

        Returns
        -------
        dict with keys:
            interpretation      : contextual interpretation
            explanation         : why this text conveys this emotion
            empathetic_response : warm response addressed to the person
            raw_llm_output      : raw string from the LLM (for debugging)
            parse_success       : bool — whether JSON parsing succeeded
        """
        messages = build_prompt(text, emotion, confidence)

        # Apply chat template
        input_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        )
        input_ids = inputs["input_ids"]
        if self.device == "cuda":
            input_ids = input_ids.to("cuda")

        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,          # greedy decoding = deterministic
                temperature=1.0,          # unused when do_sample=False
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode only the new tokens (not the prompt)
        new_tokens = output_ids[0][input_ids.shape[-1]:]
        raw_output = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        # Parse JSON from the output
        parsed, success = self._parse_json(raw_output)

        return {
            "interpretation": parsed.get(
                "interpretation", FALLBACK_RESPONSE["interpretation"]
            ),
            "explanation": parsed.get(
                "explanation", FALLBACK_RESPONSE["explanation"]
            ),
            "empathetic_response": parsed.get(
                "empathetic_response", FALLBACK_RESPONSE["empathetic_response"]
            ),
            "raw_llm_output": raw_output,
            "parse_success": success,
        }

    def _parse_json(self, raw: str) -> tuple[dict, bool]:
        """
        Try to extract a valid JSON object from the LLM output.

        Attempts (in order):
        1. Direct json.loads on the entire string
        2. Extract the first {...} block with a regex
        3. Return fallback response

        Returns (parsed_dict, success_bool)
        """
        # Attempt 1: direct parse
        try:
            parsed = json.loads(raw)
            if self._is_valid_response(parsed):
                return parsed, True
        except (json.JSONDecodeError, ValueError):
            pass

        # Attempt 2: extract first JSON block
        match = re.search(r"\{.*?\}", raw, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                if self._is_valid_response(parsed):
                    return parsed, True
            except (json.JSONDecodeError, ValueError):
                pass

        # Attempt 3: fallback
        logger.warning(f"JSON parsing failed. Raw output: {raw[:200]}")
        return FALLBACK_RESPONSE.copy(), False

    @staticmethod
    def _is_valid_response(parsed: dict) -> bool:
        """Check that all three required keys are present and non-empty."""
        required = {"interpretation", "explanation", "empathetic_response"}
        return (
            isinstance(parsed, dict)
            and required.issubset(parsed.keys())
            and all(isinstance(parsed[k], str) and parsed[k].strip() for k in required)
        )
