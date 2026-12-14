"""
inference.py
------------
Command-line interface for the full Emotion Intelligence Pipeline.

Usage
-----
Single sentence:
    python inference.py "I just got promoted and I'm thrilled!"

From a file (one sentence per line):
    python inference.py --file sentences.txt

Encoder only (no LLM):
    python inference.py --encoder-only "I'm so happy today!"

Save results to JSON:
    python inference.py --output results.json "I can't believe I failed."

Requirements
------------
Run emotion_classification_finetuning.ipynb first to produce ./saved_model/
"""

import argparse
import json
import sys
import os


def parse_args():
    parser = argparse.ArgumentParser(
        description="Emotion Intelligence Pipeline — DistilBERT + Qwen2.5-1.5B"
    )
    parser.add_argument(
        "text",
        nargs="?",
        default=None,
        help="Input text to analyse (wrap in quotes).",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to a text file with one sentence per line.",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="./saved_model",
        help="Path to the saved DistilBERT model directory (default: ./saved_model).",
    )
    parser.add_argument(
        "--decoder",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Hugging Face model ID for the decoder LLM.",
    )
    parser.add_argument(
        "--encoder-only",
        action="store_true",
        help="Run only the DistilBERT classifier, skip the LLM.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save results to a JSON file.",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable 4-bit quantization (use fp16 instead).",
    )
    return parser.parse_args()


def print_result(result: dict, encoder_only: bool = False):
    print()
    print("=" * 60)
    print(f"Input:   {result['input_text']}")
    print(f"Emotion: {result['predicted_emotion'].upper()}")
    print(f"Conf:    {result['confidence']:.4f}")
    print()
    print("All probabilities:")
    for emotion, prob in result["all_probabilities"].items():
        bar = "█" * int(prob * 30)
        print(f"  {emotion:10s} {bar} {prob:.4f}")
    if not encoder_only and "interpretation" in result:
        print()
        print(f"Interpretation:\n  {result['interpretation']}")
        print(f"\nWhy this emotion:\n  {result['explanation']}")
        print(f"\nEmpathetic Response:\n  {result['empathetic_response']}")
        if not result.get("parse_success", True):
            print("\n  [Note: LLM output fallback was used]")
    print("=" * 60)


def main():
    args = parse_args()

    # Collect input texts
    texts = []
    if args.text:
        texts.append(args.text)
    if args.file:
        if not os.path.isfile(args.file):
            print(f"Error: file '{args.file}' not found.")
            sys.exit(1)
        with open(args.file, "r", encoding="utf-8") as f:
            texts.extend([line.strip() for line in f if line.strip()])
    if not texts:
        print('Usage: python inference.py "Your sentence here"')
        print("       python inference.py --help")
        sys.exit(0)

    # Verify saved model exists
    if not os.path.isdir(args.model_dir):
        print(f"Error: saved model not found at '{args.model_dir}'.")
        print("Run emotion_classification_finetuning.ipynb first.")
        sys.exit(1)

    all_results = []

    if args.encoder_only:
        # Encoder-only mode
        from src.encoder import EmotionClassifier

        print("Loading DistilBERT classifier...")
        clf = EmotionClassifier(model_dir=args.model_dir)
        print("Ready.\n")

        for text in texts:
            result = clf.predict(text)
            print_result(result, encoder_only=True)
            all_results.append(result)

    else:
        # Full pipeline
        from src.pipeline import EmotionIntelligencePipeline

        load_in_4bit = not args.no_4bit
        pipeline = EmotionIntelligencePipeline(
            model_dir=args.model_dir,
            decoder_model=args.decoder,
            load_in_4bit=load_in_4bit,
        )

        for text in texts:
            try:
                result = pipeline.run(text)
                print_result(result)
                all_results.append(result)
            except ValueError as e:
                print(f"Error: {e}")

    # Save to JSON if requested
    if args.output and all_results:
        # Remove raw_llm_output from saved file (verbose)
        clean = [{k: v for k, v in r.items() if k != "raw_llm_output"} for r in all_results]
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(clean, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
