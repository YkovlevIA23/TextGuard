import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from lime.lime_text import LimeTextExplainer
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

import config
from parser import (
    detect_and_normalize_homoglyphs,
    split_into_fragments,
    split_into_sentences,
)


class AIDetector:
    """Модуль детекции ИИ-генерации: ruBERT + реальная перплексия (ruGPT3) + статистика + LIME."""

    def __init__(
        self,
        model_dir=config.AI_MODEL_DIR,
        perplexity_model_name: str = config.PERPLEXITY_MODEL,
        max_length: int = config.MAX_LENGTH,
    ):
        self.model_dir = model_dir
        self.perplexity_model_name = perplexity_model_name
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Классификатор (дообученный ruBERT)
        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[AutoModelForSequenceClassification] = None

        # Языковая модель для честного расчёта перплексии (грузится лениво при первом вызове)
        self.ppl_tokenizer: Optional[AutoTokenizer] = None
        self.ppl_model: Optional[AutoModelForCausalLM] = None

    def is_classifier_available(self) -> bool:
        """Проверяет, существует ли папка с обученной моделью ruBERT."""
        return (self.model_dir / "config.json").exists()

    def load_classifier(self) -> None:
        """Загружает дообученный классификатор ruBERT с диска."""
        if not self.is_classifier_available():
            raise FileNotFoundError(
                f"Обученная модель не найдена в {self.model_dir}. "
                "Сначала запусти train.py."
            )
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_dir)
        ).to(self.device)
        self.model.eval()

    def load_perplexity_model(self) -> None:
        """Загружает лёгкую локальную GPT-модель для расчёта перплексии."""
        if self.ppl_model is not None and self.ppl_tokenizer is not None:
            return
        self.ppl_tokenizer = AutoTokenizer.from_pretrained(self.perplexity_model_name)
        self.ppl_model = AutoModelForCausalLM.from_pretrained(
            self.perplexity_model_name
        ).to(self.device)
        self.ppl_model.eval()

    def predict_proba_ai(self, text: str) -> float:
        """Возвращает вероятность того, что текст сгенерирован ИИ (0.0 .. 1.0)."""
        if self.model is None or self.tokenizer is None:
            self.load_classifier()

        clean_text, _, _ = detect_and_normalize_homoglyphs(text)
        inputs = self.tokenizer(
            clean_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            return float(probs[0][1].item())

    def predict_label(self, text: str) -> Tuple[str, float]:
        """Возвращает вердикт ('ИИ' или 'ЧЕЛОВЕК') и уверенность модели (0.0 .. 1.0)."""
        ai_prob = self.predict_proba_ai(text)
        if ai_prob >= config.AI_THRESHOLD_MED:
            return "ИИ", ai_prob
        return "ЧЕЛОВЕК", 1.0 - ai_prob

    def analyze_fragments(self, text: str) -> List[Dict]:
        """
        Разбивает текст на абзацы/фрагменты и оценивает каждый.
        Возвращает список словарей с текстом, вероятностью ИИ, уровнем риска
        и данными о найденных гомоглифах / невидимых символах.
        """
        fragments = split_into_fragments(text)
        results: List[Dict] = []

        for frag in fragments:
            clean_frag, artifact_positions, invisible_count = (
                detect_and_normalize_homoglyphs(frag)
            )
            ai_prob = self.predict_proba_ai(clean_frag)
            if ai_prob >= config.AI_THRESHOLD_HIGH:
                risk = "high"
            elif ai_prob >= config.AI_THRESHOLD_MED:
                risk = "medium"
            else:
                risk = "low"

            results.append(
                {
                    "text": frag,
                    "ai_prob": ai_prob,
                    "risk": risk,
                    "artifact_positions": artifact_positions,
                    "homoglyph_count": len(artifact_positions),
                    "invisible_count": invisible_count,
                }
            )
        return results

    def calculate_perplexity(self, text: str) -> float:
        """
        Вычисляет настоящую перплексию (Perplexity) с помощью Causal LM.
        Чем ниже значение — тем предсказуемее текст (часто признак ИИ).
        """
        cleaned, _, _ = detect_and_normalize_homoglyphs(text.strip())
        if len(cleaned) < 15:
            return 0.0

        self.load_perplexity_model()
        inputs = self.ppl_tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)

        if inputs["input_ids"].shape[1] < 2:
            return 0.0

        with torch.no_grad():
            outputs = self.ppl_model(**inputs, labels=inputs["input_ids"])
            loss = float(outputs.loss.item())

        # Защита от переполнения exp() на мусорных текстах
        return float(math.exp(min(loss, 20.0)))

    @staticmethod
    def calculate_stats(text: str) -> Dict[str, float]:
        """Вычисляет базовые статистические и стилистические метрики текста."""
        sentences = split_into_sentences(text, min_length=3)
        words = [w.strip(".,!?;:\"'()[]{}«»—-") for w in text.split()]
        words = [w.lower() for w in words if w]
        unique_words = set(words)

        sent_lengths = [len(s.split()) for s in sentences] if sentences else []
        avg_sent_len = float(np.mean(sent_lengths)) if sent_lengths else 0.0
        burstiness = float(np.std(sent_lengths)) if len(sent_lengths) > 1 else 0.0
        lexical_div = len(unique_words) / len(words) if words else 0.0

        return {
            "char_count": len(text),
            "word_count": len(words),
            "sent_count": len(sentences),
            "avg_sent_len": avg_sent_len,
            "lexical_div": lexical_div,
            "burstiness": burstiness,
        }

    def explain_with_lime(
        self,
        text: str,
        num_features: int = 10,
        num_samples: int = 60,
    ) -> List[Tuple[str, float]]:
        """
        Объясняет вклад отдельных слов в предсказание классификатора через LIME.
        num_samples=60 — баланс между скоростью на CPU и наглядностью.
        """
        if self.model is None or self.tokenizer is None:
            self.load_classifier()

        def predict_proba(texts: List[str]) -> np.ndarray:
            probs_list = []
            batch_size = 8
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                inputs = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=self.max_length,
                ).to(self.device)
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
                probs_list.append(probs)
            return np.vstack(probs_list)

        text, _, _ = detect_and_normalize_homoglyphs(text)
        explainer = LimeTextExplainer(class_names=["Человек", "ИИ"])
        exp = explainer.explain_instance(
            text,
            predict_proba,
            num_features=num_features,
            num_samples=num_samples,
        )
        return exp.as_list()