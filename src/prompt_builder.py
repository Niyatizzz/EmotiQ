"""
prompt_builder.py
-----------------
Builds the prompt sent to the decoder LLM.

The prompt passes the original text, the classifier's predicted emotion,
and the confidence score. The LLM is instructed to return a strict JSON
object with three fields. It must NOT invent or override the emotion label
or confidence — those come exclusively from the classifier.
"""


SYSTEM_PROMPT = """You are an empathetic AI assistant that helps people understand their emotions.

You will receive:
- A text written by a person
- The detected emotion (classified by a machine learning model)
- The classifier confidence score (0.0 to 1.0)

Your job is to generate a JSON response with exactly three fields:
1. "interpretation": A one or two sentence contextual interpretation of what the person might be experiencing.
2. "explanation": A one or two sentence explanation of why this text conveys the detected emotion.
3. "empathetic_response": A warm, empathetic 2-3 sentence response addressed directly to the person.

Rules:
- Output ONLY valid JSON. No markdown, no code fences, no extra text before or after the JSON.
- Do NOT invent or change the emotion label or confidence score. They are provided to you.
- Keep the tone warm, non-judgmental, and human.
- If the confidence is below 0.6, acknowledge slight ambiguity in your interpretation.

Output format (strictly):
{
  "interpretation": "...",
  "explanation": "...",
  "empathetic_response": "..."
}"""


def build_prompt(text: str, emotion: str, confidence: float) -> list[dict]:
    """
    Build a chat-formatted prompt for the decoder LLM.

    Returns a list of message dicts in the standard chat template format:
        [{"role": "system", ...}, {"role": "user", ...}]

    Parameters
    ----------
    text       : the original input text
    emotion    : predicted emotion label from the classifier
    confidence : confidence score from the classifier (0.0 - 1.0)
    """
    confidence_pct = round(confidence * 100, 1)

    user_message = (
        f'Text: "{text}"\n'
        f"Detected emotion: {emotion}\n"
        f"Classifier confidence: {confidence_pct}%\n\n"
        f"Please provide your JSON response."
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
