import matplotlib
matplotlib.use("Agg")  # Без открытия окна GUI

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config


def predict_in_batches(texts, model, tokenizer, device, batch_size=config.BATCH_SIZE):
    """Предсказание по батчам без риска переполнения памяти."""
    loader = DataLoader(texts, batch_size=batch_size, shuffle=False)
    all_preds = []
    all_probs_ai = []

    model.eval()
    with torch.no_grad():
        for batch_texts in loader:
            inputs = tokenizer(
                list(batch_texts),
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=config.MAX_LENGTH,
            ).to(device)
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            all_probs_ai.extend(probs[:, 1].tolist())
            all_preds.extend(probs.argmax(axis=1).tolist())

    return np.array(all_preds), np.array(all_probs_ai)


def main():
    if not config.VAL_SPLIT_PATH.exists():
        print(f"❌ Файл {config.VAL_SPLIT_PATH} не найден. Сначала запусти train.py.")
        return

    if not config.AI_MODEL_DIR.exists():
        print(f"❌ Модель не найдена в {config.AI_MODEL_DIR}. Сначала запусти train.py.")
        return

    val_df = pd.read_csv(config.VAL_SPLIT_PATH, encoding="utf-8")
    val_texts = val_df["text"].astype(str).tolist()
    val_labels = val_df["label"].astype(int).to_numpy()
    print(f"✅ Загружена валидационная выборка: {len(val_texts)} текстов")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(config.AI_MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(config.AI_MODEL_DIR)).to(device)

    preds, _ = predict_in_batches(val_texts, model, tokenizer, device)

    acc = accuracy_score(val_labels, preds)
    prec = precision_score(val_labels, preds, zero_division=0)
    rec = recall_score(val_labels, preds, zero_division=0)
    f1 = f1_score(val_labels, preds, zero_division=0)
    cm = confusion_matrix(val_labels, preds)

    print("\n" + "=" * 55)
    print("РЕЗУЛЬТАТЫ ОЦЕНКИ НА ВАЛИДАЦИОННОЙ ВЫБОРКЕ")
    print("=" * 55)
    print(f"Accuracy:  {acc:.2%}")
    print(f"Precision: {prec:.2%}")
    print(f"Recall:    {rec:.2%}")
    print(f"F1-score:  {f1:.2%}\n")
    print(classification_report(val_labels, preds, target_names=["Human (0)", "AI (1)"], zero_division=0))

    # Сохраняем матрицу ошибок
    output_path = config.REPORTS_DIR / "confusion_matrix.png"
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Human (0)", "AI (1)"],
        yticklabels=["Human (0)", "AI (1)"],
    )
    plt.title("Матрица ошибок классификации (ruBERT)", fontsize=13)
    plt.ylabel("Реальная метка", fontsize=11)
    plt.xlabel("Предсказанная метка", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"✅ Матрица ошибок сохранена в: {output_path}")


if __name__ == "__main__":
    main()