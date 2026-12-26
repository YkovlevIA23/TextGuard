import re
from pathlib import Path
from typing import List

from pypdf import PdfReader
from docx import Document

import config


def extract_text_from_file(file_path: str | Path) -> str:
    """Извлекает текст из файлов .txt, .pdf и .docx."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    suffix = path.suffix.lower()

    if suffix == ".txt":
        return _read_txt(path)
    elif suffix == ".pdf":
        return _read_pdf(path)
    elif suffix == ".docx":
        return _read_docx(path)
    else:
        raise ValueError(f"Неподдерживаемый формат файла: {suffix}. Поддерживаются .txt, .pdf, .docx")


def _read_txt(path: Path) -> str:
    """Читает TXT с перебором популярных кодировок."""
    for encoding in ("utf-8-sig", "utf-8", "cp1251", "latin-1"):
        try:
            return normalize_text(path.read_text(encoding=encoding))
        except UnicodeDecodeError:
            continue
    return normalize_text(path.read_text(encoding="utf-8", errors="ignore"))


def _read_pdf(path: Path) -> str:
    """Извлекает текст со всех страниц PDF."""
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return normalize_text("\n\n".join(pages))


def _read_docx(path: Path) -> str:
    """Извлекает текст из абзацев и таблиц DOCX."""
    doc = Document(str(path))
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)

    return normalize_text("\n\n".join(parts))


def normalize_text(text: str) -> str:
    """Убирает лишние пробелы, переносы строк и неразрывные пробелы."""
    text = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    # Убираем переносы слов в конце строк (часто бывает в PDF)
    text = re.sub(r"-\n(?=[а-яА-Яa-zA-Z])", "", text)
    # Схлопываем множественные пробелы внутри строк
    text = re.sub(r"[ \t]+", " ", text)
    # Схлопываем 3+ переносов строк в один пустой абзац
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_sentences(text: str, min_length: int = 10) -> List[str]:
    """Разбивает текст на предложения."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    raw_sentences = re.split(r"(?<=[.!?…])\s+", cleaned)
    return [s.strip() for s in raw_sentences if len(s.strip()) >= min_length]


def split_into_fragments(
    text: str,
    min_length: int = config.MIN_FRAGMENT_LENGTH,
    max_length: int = 800,
) -> List[str]:
    """
    Разбивает текст на осмысленные фрагменты (абзацы) для детекции ИИ.
    Короткие строки склеиваются с соседними, слишком длинные режутся по предложениям.
    """
    normalized = normalize_text(text)
    if not normalized:
        return []

    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    fragments: List[str] = []
    buffer = ""

    for paragraph in raw_paragraphs:
        if len(paragraph) > max_length:
            # Сначала сбрасываем буфер
            if buffer:
                fragments.append(buffer)
                buffer = ""
            # Режем длинный абзац по предложениям
            chunk = ""
            for sent in split_into_sentences(paragraph, min_length=5):
                if len(chunk) + len(sent) + 1 <= max_length:
                    chunk = f"{chunk} {sent}".strip()
                else:
                    if chunk:
                        fragments.append(chunk)
                    chunk = sent
            if chunk:
                fragments.append(chunk)
        else:
            candidate = f"{buffer}\n{paragraph}".strip() if buffer else paragraph
            if len(candidate) < min_length:
                buffer = candidate
            elif len(candidate) <= max_length:
                if buffer:
                    fragments.append(candidate)
                    buffer = ""
                else:
                    fragments.append(paragraph)
            else:
                if buffer:
                    fragments.append(buffer)
                buffer = paragraph

    if buffer:
        if fragments and len(buffer) < min_length:
            fragments[-1] = f"{fragments[-1]}\n{buffer}"
        else:
            fragments.append(buffer)

    return [f for f in fragments if f.strip()]


if __name__ == "__main__":
    sample = (
        "Первый короткий абзац.\n\n"
        "Второй более длинный абзац про информационную безопасность и защиту документов "
        "от утечек в облачные сервисы проверки текста.\n\n"
        "Третий абзац! Он состоит из нескольких предложений. "
        "Этот текст проверяет корректность работы модуля парсинга."
    )
    print("Фрагменты:", split_into_fragments(sample))
    print("Предложения:", split_into_sentences(sample))


# Таблица латинских гомоглифов -> кириллические аналоги
HOMOGLYPHS = {
    "a": "а", "A": "А",
    "e": "е", "E": "Е",
    "o": "о", "O": "О",
    "p": "р", "P": "Р",
    "c": "с", "C": "С",
    "x": "х", "X": "Х",
    "y": "у", "Y": "У",
    "T": "Т",
    "H": "Н",
    "K": "К",
    "B": "В",
    "M": "М",
}

CYRILLIC_RE = re.compile(r"[а-яёА-ЯЁ]")
WORD_RE = re.compile(r"\w+")
INVISIBLE_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")


def detect_and_normalize_homoglyphs(text: str):
    """
    Находит подмену букв латинскими гомоглифами внутри кириллических слов
    и невидимые символы.

    Возвращает:
      - normalized_text: текст для подачи в модель / антиплагиат
      - artifact_positions: индексы подменённых символов в исходном тексте
      - invisible_count: число найденных невидимых символов
    """
    chars = list(text)
    artifact_positions = []

    for match in WORD_RE.finditer(text):
        word = match.group(0)
        start = match.start()

        # Обычную латиницу (Python, WAF, OWASP) не трогаем
        if not CYRILLIC_RE.search(word):
            continue

        for i, ch in enumerate(word):
            if ch in HOMOGLYPHS:
                chars[start + i] = HOMOGLYPHS[ch]
                artifact_positions.append(start + i)

    normalized = "".join(chars)
    invisible_count = len(INVISIBLE_RE.findall(normalized))
    normalized = INVISIBLE_RE.sub("", normalized)

    return normalized, artifact_positions, invisible_count