import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config
from parser import detect_and_normalize_homoglyphs, split_into_sentences


class PlagiarismEngine:
    """
    Гибридный движок поиска заимствований:
    семантические эмбеддинги (ruBERT-tiny2 + FAISS) + лексические шинглы (Жаккар).
    """

    def __init__(
        self,
        db_path: Path = config.PLAGIARISM_DB_PATH,
        index_path: Path = config.FAISS_INDEX_PATH,
        model_name: str = config.EMBEDDING_MODEL,
        shingle_size: int = config.SHINGLE_SIZE,
    ):
        self.db_path = Path(db_path)
        self.index_path = Path(index_path)
        self.model_name = model_name
        self.shingle_size = shingle_size

        self.model: Optional[SentenceTransformer] = None
        self.index: Optional[faiss.IndexFlatIP] = None
        self.dim: Optional[int] = None

        self.init_db()

    def init_db(self) -> None:
        """Создаёт таблицу метаданных в SQLite, если её ещё нет."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sentences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    faiss_id INTEGER UNIQUE,
                    source TEXT,
                    text TEXT
                )
                """
            )
            conn.commit()

    def clear_database(self) -> None:
        """Полностью очищает базу SQLite и индекс FAISS (используется в тестах)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM sentences")
            conn.commit()
        if self.index_path.exists():
            self.index_path.unlink()
        self.index = None

    def load_model(self) -> None:
        """Загружает bi-encoder модель и существующий индекс FAISS."""
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)
            self.dim = self.model.get_sentence_embedding_dimension()
        if self.index is None:
            self._load_or_create_index()

    def _load_or_create_index(self) -> None:
        """Загружает индекс FAISS с диска или создаёт новый пустой."""
        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
        else:
            if self.dim is None:
                self.dim = self.model.get_sentence_embedding_dimension()
            # IndexFlatIP на L2-нормализованных векторах = косинусное сходство
            self.index = faiss.IndexFlatIP(self.dim)

    def _save_index(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))

    def _encode(self, texts: List[str]) -> np.ndarray:
        """Кодирует список текстов в L2-нормализованные float32-векторы."""
        self.load_model()
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    # ==================== ЛЕКСИЧЕСКИЙ МЕТОД (ШИНГЛЫ) ====================
    @staticmethod
    def _tokenize_words(text: str) -> List[str]:
        clean_text, _, _ = detect_and_normalize_homoglyphs(text)
        return re.findall(r"[а-яёa-z0-9]+", clean_text.lower())

    def get_shingles(self, text: str) -> Set[Tuple[str, ...]]:
        """Формирует множество n-грамм слов (шинглов) для текста."""
        words = self._tokenize_words(text)
        if len(words) < self.shingle_size:
            return {tuple(words)} if words else set()
        return {
            tuple(words[i : i + self.shingle_size])
            for i in range(len(words) - self.shingle_size + 1)
        }

    def jaccard_similarity(self, text_a: str, text_b: str) -> float:
        """Коэффициент Жаккара по шинглам (0.0 .. 1.0)."""
        sh_a = self.get_shingles(text_a)
        sh_b = self.get_shingles(text_b)
        if not sh_a or not sh_b:
            return 0.0
        intersection = len(sh_a & sh_b)
        union = len(sh_a | sh_b)
        return intersection / union if union > 0 else 0.0

    # ==================== РАБОТА С БАЗОЙ ====================
    def count_records(self) -> int:
        """Возвращает количество предложений в локальной базе."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT COUNT(*) FROM sentences").fetchone()
            return int(row[0]) if row else 0

    def add_document(self, text: str, source: str = "Без названия") -> int:
        """Разбивает документ на предложения и индексирует их в SQLite + FAISS."""
        clean_text, _, _ = detect_and_normalize_homoglyphs(text)
        sentences = split_into_sentences(clean_text, min_length=12)
        if not sentences:
            return 0

        vectors = self._encode(sentences)
        start_faiss_id = self.index.ntotal
        self.index.add(vectors)
        self._save_index()

        rows = [
            (start_faiss_id + i, source, sent)
            for i, sent in enumerate(sentences)
        ]
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                "INSERT INTO sentences (faiss_id, source, text) VALUES (?, ?, ?)",
                rows,
            )
            conn.commit()

        return len(sentences)

    def check_text(self, text: str, top_k: int = 3, min_length: int = 40) -> Dict:
        """
        Проверяет текст на заимствования.
        Разделяет прямые совпадения и смысловую близость, а также
        отмечает цепочки (2+ предложений подряд из одного источника).
        """
        self.load_model()
        empty_result = {
            "matches": [],
            "total_sentences": 0,
            "direct_count": 0,
            "semantic_count": 0,
            "semantic_chain_count": 0,
            "matched_sentences": 0,
            "direct_pct": 0.0,
            "semantic_pct": 0.0,
            "uniqueness_pct": 100.0,
        }
        if self.index.ntotal == 0:
            return empty_result

        sentences = split_into_sentences(text, min_length=min_length)
        if not sentences:
            return empty_result

        cleaned_items = [detect_and_normalize_homoglyphs(s) for s in sentences]
        clean_sentences = [item[0] for item in cleaned_items]
        homoglyph_counts = [len(item[1]) for item in cleaned_items]
        invisible_counts = [item[2] for item in cleaned_items]

        query_vectors = self._encode(clean_sentences)
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vectors, k)

        unique_ids = sorted({int(idx) for row in indices for idx in row if idx >= 0})
        if not unique_ids:
            empty_result["total_sentences"] = len(sentences)
            return empty_result

        placeholders = ",".join("?" for _ in unique_ids)
        with sqlite3.connect(self.db_path) as conn:
            db_rows = conn.execute(
                f"SELECT faiss_id, source, text FROM sentences WHERE faiss_id IN ({placeholders})",
                unique_ids,
            ).fetchall()
        id_to_meta = {int(fid): (src, txt) for fid, src, txt in db_rows}

        strict_semantic_threshold = max(config.SEMANTIC_THRESHOLD, 0.86)
        matches: List[Dict] = []

        for i, sent in enumerate(sentences):
            clean_sent = clean_sentences[i]
            best_match: Optional[Dict] = None
            best_hybrid = -1.0

            for j in range(k):
                fid = int(indices[i][j])
                if fid < 0 or fid not in id_to_meta:
                    continue

                sem_score = float(max(0.0, min(1.0, scores[i][j])))
                src, db_text = id_to_meta[fid]
                lex_score = self.jaccard_similarity(clean_sent, db_text)

                hybrid = (
                    config.WEIGHT_SEMANTIC * sem_score
                    + config.WEIGHT_LEXICAL * lex_score
                )

                if hybrid > best_hybrid:
                    best_hybrid = hybrid
                    is_direct = lex_score >= config.LEXICAL_THRESHOLD
                    match_type = (
                        "Прямое совпадение"
                        if is_direct
                        else "Смысловая близость (проверить)"
                    )
                    best_match = {
                        "sentence_index": i,
                        "sentence": sent,
                        "matched_text": db_text,
                        "source": src,
                        "semantic_score": sem_score,
                        "lexical_score": lex_score,
                        "hybrid_score": hybrid,
                        "is_direct": is_direct,
                        "in_chain": False,
                        "match_type": match_type,
                        "homoglyph_count": homoglyph_counts[i],
                        "invisible_count": invisible_counts[i],
                    }

            if best_match and (
                best_match["is_direct"]
                or best_match["hybrid_score"] >= config.HYBRID_THRESHOLD
                or best_match["semantic_score"] >= strict_semantic_threshold
            ):
                matches.append(best_match)

        # Определяем цепочки: 2+ совпадений подряд из одного источника
        for idx in range(len(matches) - 1):
            curr_m = matches[idx]
            next_m = matches[idx + 1]
            if (
                next_m["sentence_index"] == curr_m["sentence_index"] + 1
                and next_m["source"] == curr_m["source"]
            ):
                curr_m["in_chain"] = True
                next_m["in_chain"] = True

        total = len(sentences)
        direct_count = sum(1 for m in matches if m["is_direct"])
        semantic_count = sum(1 for m in matches if not m["is_direct"])
        semantic_chain_count = sum(
            1 for m in matches if not m["is_direct"] and m["in_chain"]
        )

        # В уникальность вычитаем прямые совпадения и смысловые цепочки (рерайт абзацев)
        counted_plag = direct_count + semantic_chain_count
        direct_pct = (direct_count / total) * 100.0
        semantic_pct = (semantic_count / total) * 100.0
        uniqueness_pct = max(0.0, 100.0 - (counted_plag / total) * 100.0)

        return {
            "matches": matches,
            "total_sentences": total,
            "direct_count": direct_count,
            "semantic_count": semantic_count,
            "semantic_chain_count": semantic_chain_count,
            "matched_sentences": len(matches),
            "direct_pct": direct_pct,
            "semantic_pct": semantic_pct,
            "uniqueness_pct": uniqueness_pct,
        }