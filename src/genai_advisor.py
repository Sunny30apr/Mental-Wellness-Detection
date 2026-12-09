import os
import time
from google import genai
from google.genai import types

SAFETY_DISCLAIMER = (
    "Note: This AI-generated insight is for informational and reflective purposes only "
    "and is not a medical or clinical diagnosis. If you or someone else is in distress "
    "or crisis, please reach out to a qualified mental health professional or local helpline."
)


def generate_wellness_insights(
    sample_texts: list[str],
    wellness_level: int,
    wemwbs_score: float,
    tier_label: str,
    model_name: str = "gemini-2.5-flash",
    fallback_model: str = "gemini-2.5-flash-lite",
) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return (
            "GEMINI_API_KEY set nahi hai. `.env` mein `GEMINI_API_KEY` add karke "
            "GenAI personalized reflection enable kar sakte hain.\n\n"
            f"{SAFETY_DISCLAIMER}"
        )

    trimmed_samples = [t.strip()[:300] for t in sample_texts if t and t.strip()][:8]
    formatted_samples = (
        "\n".join(f"- {item}" for item in trimmed_samples)
        if trimmed_samples
        else "- No sample text provided."
    )

    prompt = f"""
You are a supportive, structured behavioral insights assistant.
A classification model analyzed text entries and produced:
- Wellness Risk Tier (1=High Distress/Low Wellness, 4=High Wellness): {wellness_level} ({tier_label})
- Calibrated WEMWBS-aligned Score (14-70 scale): {wemwbs_score:.1f}

Sample excerpts (up to 8, truncated):
{formatted_samples}

Provide a concise, structured response with three short sections:
1. Key Themes Observed (neutral summary of tone/patterns)
2. Practical Daily Reflection & Grounding Steps (3 actionable, non-clinical suggestions)
3. Support Reminder (brief encouragement to talk to trusted people or professionals when needed)

Keep the tone calm, non-judgmental, and avoid diagnosing any medical condition.
"""

    client = genai.Client(api_key=api_key)
    models_to_try = [m for m in [model_name, fallback_model] if m]
    last_exc = None

    for current_model in models_to_try:
        for attempt in range(1, 4):  # up to 3 retries with backoff
            try:
                response = client.models.generate_content(
                    model=current_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.4,
                        max_output_tokens=600,
                    ),
                )
                text = (response.text or "").strip()
                if text:
                    return f"{text}\n\n{SAFETY_DISCLAIMER}"
            except Exception as exc:
                last_exc = exc
                err_str = str(exc)
                is_transient = "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str
                if is_transient and attempt < 3:
                    time.sleep(1.5 * attempt)
                    continue
                break

    return (
        f"GenAI insight generation temporarily unavailable after retries: {last_exc}\n\n"
        f"{SAFETY_DISCLAIMER}"
    )