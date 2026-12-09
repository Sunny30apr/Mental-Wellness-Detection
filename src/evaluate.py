import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    mean_squared_error,
)
from transformers import AutoTokenizer, DistilBertForSequenceClassification

from src.config import FINAL_DATASET_PATH, MODEL_DIR, MAX_LEN, RANDOM_STATE
from src.preprocess import clean_text
from src.train_distilbert import WellnessDataset


def evaluate_saved_model(batch_size: int = 32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(FINAL_DATASET_PATH)
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

    texts = df["clean_text"].astype(str).tolist()
    labels = df["wellness_level"].astype(int).tolist()

    _, X_val, _, y_val = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    model.eval()

    val_dataset = WellnessDataset(X_val, y_val, tokenizer, max_len=MAX_LEN)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    preds_list, targets_list = [], []
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)
            preds_list.extend(preds.cpu().numpy() + 1)
            targets_list.extend(batch["labels"].numpy() + 1)

    y_true = np.array(targets_list)
    y_pred = np.array(preds_list)

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    mse = mean_squared_error(y_true, y_pred)

    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"MSE       : {mse:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))


if __name__ == "__main__":
    evaluate_saved_model()