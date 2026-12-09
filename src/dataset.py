import pandas as pd
from src.config import RAW_DATA_DIR, FINAL_DATASET_PATH


def load_emotion_txt(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if ";" in line:
                text, label = line.strip().rsplit(";", 1)
                rows.append([text, label])
    return pd.DataFrame(rows, columns=["text", "label"])


def map_to_wellness(row):
    label = str(row["label"]).strip().lower()
    source = row["source"]

    if source == "twitter_depression":
        return 1 if label == "1" else 4

    if source == "emotion_nlp":
        if label in ["sadness", "fear"]:
            return 1
        if label in ["anger"]:
            return 2
        if label in ["surprise"]:
            return 3
        if label in ["joy", "love"]:
            return 4

    if source == "mental_health_combined":
        if label in ["depression", "suicidal", "self-harm"]:
            return 1
        if label in ["anxiety", "stress"]:
            return 2
        if label in ["neutral"]:
            return 3
        if label in ["positive", "normal"]:
            return 4

    return None


def build_wellness_dataset(save_path=FINAL_DATASET_PATH):
    twitter_df = pd.read_csv(RAW_DATA_DIR / "Mental-Health-Twitter.csv")
    twitter_df = twitter_df.rename(columns={"post_text": "text"})[["text", "label"]]
    twitter_df["source"] = "twitter_depression"

    emotion_df = pd.concat(
        [
            load_emotion_txt(RAW_DATA_DIR / "train.txt"),
            load_emotion_txt(RAW_DATA_DIR / "test.txt"),
            load_emotion_txt(RAW_DATA_DIR / "val.txt"),
        ],
        ignore_index=True,
    )
    emotion_df["source"] = "emotion_nlp"

    combined_df = pd.read_csv(RAW_DATA_DIR / "Combined Data.csv")
    combined_df = combined_df.rename(columns={"statement": "text", "status": "label"})[
        ["text", "label"]
    ]
    combined_df["source"] = "mental_health_combined"

    merged_df = pd.concat([twitter_df, emotion_df, combined_df], ignore_index=True)
    merged_df = merged_df.dropna(subset=["text", "label"])
    merged_df["text"] = merged_df["text"].astype(str)
    merged_df["label"] = merged_df["label"].astype(str)

    merged_df["wellness_level"] = merged_df.apply(map_to_wellness, axis=1)
    merged_df = merged_df.dropna(subset=["wellness_level"])
    merged_df["wellness_level"] = merged_df["wellness_level"].astype(int)

    merged_df.to_csv(save_path, index=False)
    return merged_df


if __name__ == "__main__":
    df = build_wellness_dataset()
    print("Saved dataset:", df.shape)
    print(df["wellness_level"].value_counts().sort_index())