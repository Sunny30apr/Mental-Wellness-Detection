import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoTokenizer, DistilBertForSequenceClassification

from src.config import (
    FINAL_DATASET_PATH,
    MODEL_DIR,
    BASE_MODEL_NAME,
    MAX_LEN,
    RANDOM_STATE,
)
from src.preprocess import clean_text


class WellnessDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
        self.encodings = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        # Map wellness_level (1..4) -> class index (0..3)
        self.labels = torch.tensor(np.asarray(labels, dtype=int) - 1, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def train_model(
    epochs: int = 1,
    batch_size: int = 16,
    lr: float = 2e-5,
    use_class_weights: bool = False,
    max_train_samples: int | None = 2000,
    max_val_samples: int | None = 500,
    log_every: int = 200,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}", flush=True)

    df = pd.read_csv(FINAL_DATASET_PATH)
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

    texts = df["clean_text"].astype(str).tolist()
    labels = df["wellness_level"].astype(int).tolist()

    X_train, X_val, y_train, y_val = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    if max_train_samples is not None:
        X_train = X_train[:max_train_samples]
        y_train = y_train[:max_train_samples]
    if max_val_samples is not None:
        X_val = X_val[:max_val_samples]
        y_val = y_val[:max_val_samples]

    print(
        f"Using samples -> Train: {len(X_train)} | Val: {len(X_val)} | Epochs: {epochs}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    train_dataset = WellnessDataset(X_train, y_train, tokenizer)
    val_dataset = WellnessDataset(X_val, y_val, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size * 2, shuffle=False)

    model = DistilBertForSequenceClassification.from_pretrained(
        BASE_MODEL_NAME, num_labels=4
    ).to(device)

    class_weights = None
    if use_class_weights:
        weights = compute_class_weight(
            class_weight="balanced",
            classes=np.array([1, 2, 3, 4]),
            y=np.array(y_train, dtype=int),
        )
        class_weights = torch.tensor(weights, dtype=torch.float).to(device)

    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = AdamW(model.parameters(), lr=lr)

    best_val_f1 = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        total_steps = len(train_loader)

        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            batch_labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = loss_fn(outputs.logits, batch_labels)

            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

            if step % log_every == 0 or step == total_steps:
                print(
                    f"Epoch {epoch}/{epochs} | Step {step}/{total_steps} | "
                    f"Batch Loss: {loss.item():.4f}",
                    flush=True,
                )

        avg_train_loss = total_train_loss / total_steps

        # Validation pass
        model.eval()
        total_val_loss = 0.0
        val_preds, val_targets = [], []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                batch_labels = batch["labels"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = loss_fn(outputs.logits, batch_labels)
                total_val_loss += loss.item()

                preds = torch.argmax(outputs.logits, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(batch_labels.cpu().numpy())

        avg_val_loss = total_val_loss / len(val_loader)
        val_f1 = f1_score(val_targets, val_preds, average="weighted")

        print(
            f"Epoch {epoch}/{epochs} Done | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Val Weighted F1: {val_f1:.4f}",
            flush=True,
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)
            print(
                f"Saved model to {MODEL_DIR} (Val F1: {best_val_f1:.4f})",
                flush=True,
            )


if __name__ == "__main__":
    # Quick end-to-end test settings:
    # Full dataset training ke liye max_train_samples=None, max_val_samples=None, epochs=3 kar dein
    train_model(
        epochs=1,
        batch_size=16,
        lr=2e-5,
        use_class_weights=False,
        max_train_samples=2000,
        max_val_samples=500,
        log_every=25,
    )