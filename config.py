from pathlib import Path

# === БАЗОВЫЕ ПУТИ ===
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Создаём рабочие папки автоматически, если их нет
for directory in (DATA_DIR, MODELS_DIR, REPORTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# === ДАТАСЕТЫ ===
DATASET_PATH = BASE_DIR / "dataset.csv"
VAL_SPLIT_PATH = DATA_DIR / "val_split.csv"
TRAIN_SPLIT_PATH = DATA_DIR / "train_split.csv"

# === МОДЕЛИ ===
# Базовая модель для дообучения детектора ИИ
AI_BASE_MODEL = "ai-forever/ruBert-base"
# Папка, куда сохранится дообученная модель детектора
AI_MODEL_DIR = MODELS_DIR / "ai_detector_rubert"

# Лёгкая локальная GPT-модель для расчёта НАСТОЯЩЕЙ перплексии (Perplexity)
PERPLEXITY_MODEL = str(MODELS_DIR / "rugpt3small_safe")

# Отдельная bi-encoder модель для семантического антиплагиата (не классификатор!)
EMBEDDING_MODEL = "cointegrated/rubert-tiny2"

# === ПАРАМЕТРЫ ДЕТЕКТОРА ИИ ===
MAX_LENGTH = 256              # Единая длина для обучения и инференса
BATCH_SIZE = 8
EPOCHS = 5                    # Вместо 15, чтобы не было переобучения
LEARNING_RATE = 2e-5
RANDOM_STATE = 42

# Пороги вероятности ИИ
AI_THRESHOLD_HIGH = 0.70      # Красная зона (высокий риск ИИ)
AI_THRESHOLD_MED = 0.50       # Жёлтая зона (подозрительный фрагмент)

# === ПАРАМЕТРЫ АНТИПЛАГИАТА (ГИБРИДНЫЙ ПОИСК) ===
PLAGIARISM_DB_PATH = DATA_DIR / "plagiarism.db"
FAISS_INDEX_PATH = DATA_DIR / "plagiarism.index"
TEST_DB_PATH = DATA_DIR / "test_plagiarism.db"
TEST_FAISS_PATH = DATA_DIR / "test_plagiarism.index"

SHINGLE_SIZE = 4              # Размер шингла (в словах) для лексического поиска
SEMANTIC_THRESHOLD = 0.80     # Порог косинусной близости для cointegrated/rubert-tiny2
LEXICAL_THRESHOLD = 0.25      # Порог Жаккара по шинглам для прямых заимствований
HYBRID_THRESHOLD = 0.55       # Итоговый порог заимствования
# Веса гибридной оценки (в сумме 1.0)
WEIGHT_SEMANTIC = 0.65
WEIGHT_LEXICAL = 0.35

# === ПАРСИНГ И СЕГМЕНТАЦИЯ ===
MIN_FRAGMENT_LENGTH = 40      # Минимальная длина фрагмента (символов) для анализа