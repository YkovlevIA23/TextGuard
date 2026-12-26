import config
from plagiarism_engine import PlagiarismEngine


def main():
    print("=" * 60)
    print("ТЕСТ ГИБРИДНОГО АНТИПЛАГИАТА (FAISS + ШИНГЛЫ)")
    print("=" * 60)

    engine = PlagiarismEngine(
        db_path=config.TEST_DB_PATH,
        index_path=config.TEST_FAISS_PATH,
    )

    # Очищаем ТОЛЬКО тестовую базу
    engine.clear_database()
    print(f"🧹 Тестовая база очищена: {config.TEST_DB_PATH}")

    print("\n📚 Загружаем модель и добавляем эталонные документы...")
    base_doc_1 = (
        "Уважаемый клиент! Ваш банковский счёт был временно заблокирован. "
        "Для разблокировки срочно перейдите по ссылке и подтвердите свои данные."
    )
    base_doc_2 = (
        "В современном мире кибербезопасность становится критически важной для бизнеса. "
        "Каждый день злоумышленники разрабатывают новые способы фишинга и социальной инженерии."
    )

    n1 = engine.add_document(base_doc_1, source="Фишинговое письмо №1")
    n2 = engine.add_document(base_doc_2, source="Отчёт по ИБ №2")
    print(f"✅ Проиндексировано предложений: {n1 + n2} (всего в БД: {engine.count_records()})")

    test_cases = [
        (
            "Почти точная копия",
            "Уважаемый клиент! Ваш банковский счёт заблокирован. "
            "Для разблокировки срочно перейдите по ссылке и подтвердите данные.",
        ),
        (
            "Перефразированный текст (рерайт)",
            "Кибербезопасность крайне важна для компаний, потому что хакеры постоянно придумывают новые схемы обмана и фишинга.",
        ),
        (
            "Уникальный текст (не должен совпасть)",
            "Вчера я приготовил пасту карбонара по классическому итальянскому рецепту с сыром пармезан.",
        ),
    ]

    print("\n🔍 Запуск проверки...")
    for title, test_text in test_cases:
        print(f"\n--- {title} ---")
        print(f"Текст: {test_text}")

        matches = engine.check_text(test_text)
        if matches:
            print(f"⚠️  Найдены совпадения ({len(matches)}):")
            for m in matches:
                print(f"   • Тип:        {m['match_type']}")
                print(f"   • Источник:   {m['source']}")
                print(f"   • Гибрид:     {m['hybrid_score']:.1%} "
                      f"(семантика: {m['semantic_score']:.1%}, шинглы: {m['lexical_score']:.1%})")
                print(f"   • Оригинал:   «{m['matched_text']}»")
        else:
            print("✅ Совпадений не найдено (текст уникален)")

    print("\n" + "=" * 60)
    print("ТЕСТ ЗАВЕРШЁН")
    print("=" * 60)


if __name__ == "__main__":
    main()