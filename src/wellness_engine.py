import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.config import (
    MODEL_DIR,
    MAX_LEN,
    WEMWBS_MIN,
    WEMWBS_MAX,
    WELLNESS_LABELS,
)
from src.preprocess import clean_text
from src.fetchers import fetch_reddit_posts


class WellnessEngine:
    def __init__(self, model_dir=MODEL_DIR, max_len: int = MAX_LEN):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(
            self.device
        )
        self.model.eval()

    def predict_posts(self, posts: list[str]) -> list[int]:
        cleaned = [clean_text(p) for p in posts]
        valid_indices = [i for i, t in enumerate(cleaned) if len(t) > 0]
        if not valid_indices:
            return []

        valid_texts = [cleaned[i] for i in valid_indices]
        enc = self.tokenizer(
            valid_texts,
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}

        with torch.no_grad():
            outputs = self.model(**enc)
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy() + 1

        return [int(x) for x in preds]

    @staticmethod
    def map_continuous_to_wemwbs(avg_score: float) -> float:
        clamped = float(np.clip(avg_score, 1.0, 4.0))
        score = WEMWBS_MIN + ((clamped - 1.0) / 3.0) * (WEMWBS_MAX - WEMWBS_MIN)
        return round(score, 1)

    def analyze_posts(self, posts: list[str], min_posts: int = 2) -> dict:
        if not posts or len(posts) < min_posts:
            return {"status": "error", "message": "Not enough posts to analyze data"}

        levels = self.predict_posts(posts)
        if len(levels) < min_posts:
            return {
                "status": "error",
                "message": "Not enough valid text posts after preprocessing",
            }

        continuous_avg = float(np.mean(levels))
        discrete_level = int(np.clip(round(continuous_avg), 1, 4))
        wemwbs_score = self.map_continuous_to_wemwbs(continuous_avg)

        return {
            "status": "ok",
            "posts_analyzed": len(levels),
            "avg_wellness_score": round(continuous_avg, 2),
            "wellness_level": discrete_level,
            "wemwbs_score": wemwbs_score,
            "interpretation": WELLNESS_LABELS[discrete_level],
            "per_post_levels": levels,
        }

    def analyze_reddit_user(self, username: str) -> dict:
        fetched = fetch_reddit_posts(username)
        if fetched.get("status") != "ok":
            return fetched

        result = self.analyze_posts(fetched["posts"])
        if result.get("status") != "ok":
            return result

        result["platform"] = "reddit"
        result["username"] = username
        return result