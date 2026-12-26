import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

import config


def load_dataset(csv_path) -> pd.DataFrame:
    """Загружает и очищает датасет с колонками 'text' и 'label'."""
    df = pd.read_csv(csv_path, encoding="utf-8")

    required_cols = {"text", "label"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"В {csv_path} должны быть колонки {required_cols}, найдены: {set(df.columns)}")

    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    df["label"] = df["label"].astype(int)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    print(f"✅ Загружен датасет: {csv_path}")
    print(f"   Всего уникальных текстов: {len(df)}")
    print(f"   Human (0): {(df['label'] == 0).sum()}")
    print(f"   AI (1):    {(df['label'] == 1).sum()}\n")
    return df


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=config.MAX_LENGTH):
        self.encodings = tokenizer(
            [str(t) for t in texts],
            truncation=True,
            padding=True,
            max_length=max_length,
        )
        self.labels = [int(y) for y in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx], dtype=torch.long) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="binary", zero_division=0),
    }


def main():
    print("=" * 55)
    print("ОБУЧЕНИЕ ДЕТЕКТОРА ИИ-ТЕКСТОВ (ruBERT)")
    print("=" * 55)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🖥  Устройство: {device.upper()}")

    df = load_dataset(config.DATASET_PATH)
    if len(df) < 10:
        print("❌ Слишком мало текстов в dataset.csv (нужно минимум 10).")
        return

    # Разделение с сохранением сплитов для честной оценки в evaluate.py
    train_df, val_df = train_test_split(
        df,
        test_size=0.2,
        random_state=config.RANDOM_STATE,
        stratify=df["label"],
    )
    train_df.to_csv(config.TRAIN_SPLIT_PATH, index=False, encoding="utf-8")
    val_df.to_csv(config.VAL_SPLIT_PATH, index=False, encoding="utf-8")
    print(f"✂️  Разделение сохранено: train={len(train_df)}, val={len(val_df)}\n")

    print(f"🤖 Загрузка базовой модели: {config.AI_BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(config.AI_BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.AI_BASE_MODEL,
        num_labels=2,
        revision="5d5ff77c00c76b9304231b49567d102c8151f53e",
        use_safetensors=True,
    )

    train_dataset = TextDataset(train_df["text"].tolist(), train_df["label"].tolist(), tokenizer)
    val_dataset = TextDataset(val_df["text"].tolist(), val_df["label"].tolist(), tokenizer)

    checkpoints_dir = config.MODELS_DIR / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        num_train_epochs=config.EPOCHS,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        warmup_steps=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
        load_best_model_at_end=False,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=10,
        report_to="none",
        seed=config.RANDOM_STATE,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    print("\n🚀 Запуск обучения...")
    trainer.train()

    print("\n📊 Финальная оценка лучшего чекпоинта на val:")
    metrics = trainer.evaluate()
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"   {key}: {value:.4f}")

    config.AI_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(config.AI_MODEL_DIR))
    tokenizer.save_pretrained(str(config.AI_MODEL_DIR))
    print(f"\n💾 Лучшая модель сохранена в: {config.AI_MODEL_DIR}")


if __name__ == "__main__":
    main()