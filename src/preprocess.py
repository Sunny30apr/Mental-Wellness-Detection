import re
import emoji
import pandas as pd


def clean_text(text: str) -> str:
    if text is None or pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)

    try:
        text = emoji.demojize(text, language="en")
    except Exception:
        pass

    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text