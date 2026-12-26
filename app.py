import datetime
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import config
from ai_detector import AIDetector
from parser import extract_text_from_file
from plagiarism_engine import PlagiarismEngine

# Настройка внешнего вида CustomTkinter
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class TextGuardApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("TextGuard — Локальный анализ текстов (ИИ + Антиплагиат)")
        self.geometry("1180x820")
        self.minsize(980, 680)

        # Движки
        self.ai_detector = AIDetector()
        self.plag_engine = PlagiarismEngine()

        # Состояние для экспорта отчёта
        self.last_ai_report = ""
        self.last_plag_report = ""
        self.current_fig = None
        self.canvas_widget = None

        self._build_layout()
        self._update_status_badge()

    def apply_highlight_theme(self):
        is_light = ctk.get_appearance_mode().lower() == "light"

        if isinstance(self.highlight_text, ctk.CTkTextbox):
            if is_light:
                self.highlight_text.configure(fg_color="#FFFFFF", text_color="#1A1A1A")
            else:
                self.highlight_text.configure(fg_color="#1E1E1E", text_color="#F0F0F0")
        else:
            if is_light:
                self.highlight_text.configure(bg="#FFFFFF", fg="#1A1A1A", insertbackground="#1A1A1A")
            else:
                self.highlight_text.configure(bg="#1E1E1E", fg="#F0F0F0", insertbackground="#F0F0F0")

        if is_light:
            self.highlight_text.tag_configure("high", background="#FEE2E2", foreground="#991B1B")
            self.highlight_text.tag_configure("medium", background="#FEF3C7", foreground="#92400E")
            self.highlight_text.tag_configure("low", background="#DCFCE7", foreground="#166534")
            self.highlight_text.tag_configure("homoglyph", background="#1D4ED8", foreground="#FFFFFF")
        else:
            self.highlight_text.tag_configure("high", background="#7f1d1d", foreground="#fecaca")
            self.highlight_text.tag_configure("medium", background="#78350f", foreground="#fde68a")
            self.highlight_text.tag_configure("low", background="#14532d", foreground="#bbf7d0")
            self.highlight_text.tag_configure("homoglyph", background="#1d4ed8", foreground="#ffffff")

    # ==================== КАРКАС ИНТЕРФЕЙСА ====================
    def _build_layout(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Левое меню (Sidebar)
        self.sidebar = ctk.CTkFrame(self, width=230, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(5, weight=1)

        ctk.CTkLabel(
            self.sidebar,
            text="🛡 TextGuard",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).grid(row=0, column=0, padx=20, pady=(24, 4))

        ctk.CTkLabel(
            self.sidebar,
            text="Автономный анализ ИБ",
            font=ctk.CTkFont(size=12),
            text_color="gray",
        ).grid(row=1, column=0, padx=20, pady=(0, 24))

        self.btn_nav_ai = ctk.CTkButton(
            self.sidebar,
            text="🤖  Детектор ИИ",
            height=40,
            anchor="w",
            command=lambda: self._switch_page("ai"),
        )
        self.btn_nav_ai.grid(row=2, column=0, padx=16, pady=6, sticky="ew")

        self.btn_nav_plag = ctk.CTkButton(
            self.sidebar,
            text="🔍  Антиплагиат",
            height=40,
            anchor="w",
            fg_color="transparent",
            text_color=("gray10", "gray90"),
            command=lambda: self._switch_page("plag"),
        )
        self.btn_nav_plag.grid(row=3, column=0, padx=16, pady=6, sticky="ew")

        self.btn_nav_about = ctk.CTkButton(
            self.sidebar,
            text="ℹ️  Статус системы",
            height=40,
            anchor="w",
            fg_color="transparent",
            text_color=("gray10", "gray90"),
            command=lambda: self._switch_page("about"),
        )
        self.btn_nav_about.grid(row=4, column=0, padx=16, pady=6, sticky="ew")

        # Нижний блок сайдбара
        self.db_count_label = ctk.CTkLabel(
            self.sidebar,
            text="База: 0 предл.",
            font=ctk.CTkFont(size=12),
            text_color="gray",
        )
        self.db_count_label.grid(row=6, column=0, padx=20, pady=(10, 4))

        self.theme_switch = ctk.CTkSwitch(
            self.sidebar,
            text="Светлая тема",
            command=self._toggle_theme,
        )
        self.theme_switch.grid(row=7, column=0, padx=20, pady=(8, 22))

        # Контейнер страниц справа
        self.container = ctk.CTkFrame(self, fg_color="transparent")
        self.container.grid(row=0, column=1, sticky="nsew", padx=18, pady=18)
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)

        self.page_ai = self._build_ai_page()
        self.page_plag = self._build_plag_page()
        self.page_about = self._build_about_page()

        self._switch_page("ai")

    def _switch_page(self, page_name: str):
        for frame in (self.page_ai, self.page_plag, self.page_about):
            frame.grid_forget()

        active_color = ("#3b8ed0", "#1f6aa5")
        inactive_color = "transparent"
        inactive_text = ("gray10", "gray90")

        self.btn_nav_ai.configure(
            fg_color=active_color if page_name == "ai" else inactive_color,
            text_color="white" if page_name == "ai" else inactive_text,
        )
        self.btn_nav_plag.configure(
            fg_color=active_color if page_name == "plag" else inactive_color,
            text_color="white" if page_name == "plag" else inactive_text,
        )
        self.btn_nav_about.configure(
            fg_color=active_color if page_name == "about" else inactive_color,
            text_color="white" if page_name == "about" else inactive_text,
        )

        if page_name == "ai":
            self.page_ai.grid(row=0, column=0, sticky="nsew")
        elif page_name == "plag":
            self.page_plag.grid(row=0, column=0, sticky="nsew")
            self._update_status_badge()
        else:
            self._refresh_about_info()
            self.page_about.grid(row=0, column=0, sticky="nsew")

    def _toggle_theme(self):
        mode = "light" if self.theme_switch.get() == 1 else "dark"
        ctk.set_appearance_mode(mode)
        self.apply_highlight_theme()

    def _update_status_badge(self):
        try:
            count = self.plag_engine.count_records()
            self.db_count_label.configure(text=f"База: {count} предл.")
        except Exception:
            self.db_count_label.configure(text="База: ошибка")

    # ==================== СТРАНИЦА 1: ДЕТЕКТОР ИИ ====================
    def _build_ai_page(self):
        frame = ctk.CTkFrame(self.container, fg_color="transparent")
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(2, weight=1)
        frame.grid_rowconfigure(4, weight=1)

        # Заголовок + статус
        header = ctk.CTkFrame(frame, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ctk.CTkLabel(
            header,
            text="Детектор ИИ-генерации",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).pack(side="left")

        self.ai_status_label = ctk.CTkLabel(
            header,
            text="Готов к анализу",
            font=ctk.CTkFont(size=12),
            text_color="gray",
        )
        self.ai_status_label.pack(side="right", padx=6)

        # Панель кнопок ввода
        toolbar = ctk.CTkFrame(frame, fg_color="transparent")
        toolbar.grid(row=1, column=0, sticky="ew", pady=(0, 8))

        ctk.CTkButton(
            toolbar,
            text="📂 Загрузить файл (PDF/DOCX/TXT)",
            width=230,
            command=lambda: self._load_file_into(self.ai_textbox),
        ).pack(side="left", padx=(0, 8))

        self.btn_ai_check = ctk.CTkButton(
            toolbar,
            text="▶ Проверить на ИИ",
            fg_color="#2e7d32",
            hover_color="#1b5e20",
            command=self._start_ai_check,
        )
        self.btn_ai_check.pack(side="left", padx=4)

        self.btn_ai_deep = ctk.CTkButton(
            toolbar,
            text="📊 Метрики + LIME",
            fg_color="#1565c0",
            hover_color="#0d47a1",
            command=self._start_deep_analysis,
        )
        self.btn_ai_deep.pack(side="left", padx=4)

        self.btn_full_analysis = ctk.CTkButton(
            toolbar,
            text="⚡ Полный анализ",
            fg_color="#6a1b9a",
            hover_color="#4a148c",
            command=self._start_full_analysis,
        )
        self.btn_full_analysis.pack(side="left", padx=4)

        ctk.CTkButton(
            toolbar,
            text="💾 Сохранить отчёт",
            fg_color="gray35",
            hover_color="gray25",
            width=140,
            command=lambda: self._save_report(self.last_ai_report, "ai_report"),
        ).pack(side="right", padx=(6, 0))

        ctk.CTkButton(
            toolbar,
            text="Очистить",
            fg_color="#c62828",
            hover_color="#8e0000",
            width=90,
            command=self._clear_ai_page,
        ).pack(side="right", padx=4)

        # Поле ввода текста
        self.ai_textbox = ctk.CTkTextbox(frame, font=ctk.CTkFont(size=13), wrap="word")
        self.ai_textbox.grid(row=2, column=0, sticky="nsew", pady=(0, 10))

        # Карточка результата
        result_card = ctk.CTkFrame(frame, corner_radius=10)
        result_card.grid(row=3, column=0, sticky="ew", pady=(0, 10))
        result_card.grid_columnconfigure(1, weight=1)

        self.ai_verdict_label = ctk.CTkLabel(
            result_card,
            text="Вердикт: —",
            font=ctk.CTkFont(size=16, weight="bold"),
        )
        self.ai_verdict_label.grid(row=0, column=0, padx=16, pady=12, sticky="w")

        self.ai_progress = ctk.CTkProgressBar(result_card, height=14)
        self.ai_progress.set(0)
        self.ai_progress.grid(row=0, column=1, padx=16, pady=12, sticky="ew")

        self.ai_prob_label = ctk.CTkLabel(
            result_card,
            text="0.0%",
            font=ctk.CTkFont(size=15, weight="bold"),
            width=70,
        )
        self.ai_prob_label.grid(row=0, column=2, padx=16, pady=12)

        # Нижние вкладки результатов
        self.ai_tabs = ctk.CTkTabview(frame)
        self.ai_tabs.grid(row=4, column=0, sticky="nsew")

        tab_hl = self.ai_tabs.add("🎨 Подсветка фрагментов")
        tab_chart = self.ai_tabs.add("📈 График")
        tab_metrics = self.ai_tabs.add("📊 Метрики и Perplexity")
        tab_lime = self.ai_tabs.add("🧠 Влияние слов (LIME)")

        # Подсветка (обычный tk.Text для надёжной работы тегов фона)
        self.highlight_text = tk.Text(
            tab_hl,
            wrap="word",
            font=("Segoe UI", 11),
            bg="#1e1e1e",
            fg="#f0f0f0",
            relief="flat",
            padx=12,
            pady=10,
            state="disabled",
        )
        self.highlight_text.pack(fill="both", expand=True)
        self.apply_highlight_theme()
        self.highlight_text.tag_raise("homoglyph")

        # График
        self.chart_container = ctk.CTkFrame(tab_chart, fg_color="transparent")
        self.chart_container.pack(fill="both", expand=True)

        # Метрики
        self.metrics_textbox = ctk.CTkTextbox(tab_metrics, font=ctk.CTkFont(size=13), wrap="word")
        self.metrics_textbox.pack(fill="both", expand=True)

        # LIME
        self.lime_textbox = ctk.CTkTextbox(tab_lime, font=ctk.CTkFont(family="Consolas", size=12), wrap="word")
        self.lime_textbox.pack(fill="both", expand=True)

        return frame

    # ==================== СТРАНИЦА 2: АНТИПЛАГИАТ ====================
    def _build_plag_page(self):
        frame = ctk.CTkFrame(self.container, fg_color="transparent")
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(3, weight=1)
        frame.grid_rowconfigure(5, weight=1)

        ctk.CTkLabel(
            frame,
            text="Гибридный антиплагиат (FAISS + шинглы)",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 8))

        # Поле названия источника
        src_row = ctk.CTkFrame(frame, fg_color="transparent")
        src_row.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        ctk.CTkLabel(src_row, text="Источник (для добавления в базу):").pack(side="left", padx=(0, 8))
        self.plag_source_entry = ctk.CTkEntry(src_row, placeholder_text="Например: Курсовая работа 2026.docx")
        self.plag_source_entry.pack(side="left", fill="x", expand=True)

        # Кнопки
        toolbar = ctk.CTkFrame(frame, fg_color="transparent")
        toolbar.grid(row=2, column=0, sticky="ew", pady=(0, 8))

        ctk.CTkButton(
            toolbar,
            text="📂 Загрузить файл",
            width=160,
            command=lambda: self._load_file_into(self.plag_textbox, fill_source=True),
        ).pack(side="left", padx=(0, 8))

        self.btn_plag_add = ctk.CTkButton(
            toolbar,
            text="➕ Добавить в базу",
            fg_color="#1565c0",
            hover_color="#0d47a1",
            command=self._start_add_to_db,
        )
        self.btn_plag_add.pack(side="left", padx=4)

        self.btn_plag_check = ctk.CTkButton(
            toolbar,
            text="🔍 Проверить на плагиат",
            fg_color="#2e7d32",
            hover_color="#1b5e20",
            command=self._start_plag_check,
        )
        self.btn_plag_check.pack(side="left", padx=4)

        ctk.CTkButton(
            toolbar,
            text="💾 Сохранить отчёт",
            fg_color="gray35",
            hover_color="gray25",
            width=140,
            command=lambda: self._save_report(self.last_plag_report, "plagiarism_report"),
        ).pack(side="right", padx=(6, 0))

        ctk.CTkButton(
            toolbar,
            text="Очистить",
            fg_color="#c62828",
            hover_color="#8e0000",
            width=90,
            command=self._clear_plag_page,
        ).pack(side="right", padx=4)

        # Поле ввода
        self.plag_textbox = ctk.CTkTextbox(frame, font=ctk.CTkFont(size=13), wrap="word")
        self.plag_textbox.grid(row=3, column=0, sticky="nsew", pady=(0, 10))

        self.plag_status_label = ctk.CTkLabel(
            frame,
            text="Результаты проверки:",
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self.plag_status_label.grid(row=4, column=0, sticky="w", pady=(0, 6))

        self.plag_result_box = ctk.CTkTextbox(frame, font=ctk.CTkFont(size=13), wrap="word")
        self.plag_result_box.grid(row=5, column=0, sticky="nsew")

        return frame

    # ==================== СТРАНИЦА 3: СТАТУС СИСТЕМЫ ====================
    def _build_about_page(self):
        frame = ctk.CTkFrame(self.container, fg_color="transparent")
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            frame,
            text="Статус локальной системы",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 10))

        self.about_box = ctk.CTkTextbox(frame, font=ctk.CTkFont(family="Consolas", size=13), wrap="word")
        self.about_box.grid(row=1, column=0, sticky="nsew")
        return frame

    def _refresh_about_info(self):
        classifier_ok = self.ai_detector.is_classifier_available()
        db_count = self.plag_engine.count_records()

        info = (
            "=== КОНФИГУРАЦИЯ TEXTGUARD ===\n\n"
            f"• Модель классификации ИИ:    {config.AI_BASE_MODEL}\n"
            f"• Обученная модель найдена:   {'ДА' if classifier_ok else 'НЕТ (запустите train.py)'}\n"
            f"• Путь к модели ИИ:           {config.AI_MODEL_DIR}\n\n"
            f"• Модель перплексии:          {config.PERPLEXITY_MODEL}\n"
            f"• Модель эмбеддингов (FAISS): {config.EMBEDDING_MODEL}\n"
            f"• Предложений в базе плагиата:{db_count}\n"
            f"• Размер шингла (Жаккар):     {config.SHINGLE_SIZE}\n"
            f"• Пороги ИИ (ср. / выс.):     {config.AI_THRESHOLD_MED:.0%} / {config.AI_THRESHOLD_HIGH:.0%}\n"
            f"• Порог гибридного плагиата:  {config.HYBRID_THRESHOLD:.0%}\n"
            f"• Веса (семантика / шинглы):  {config.WEIGHT_SEMANTIC:.2f} / {config.WEIGHT_LEXICAL:.2f}\n\n"
            "• Поддерживаемые форматы:     .txt, .pdf, .docx\n"
            "• Режим работы:               локальная обработка внутри периметра\n"
            f"• Папка отчётов:              {config.REPORTS_DIR}\n"
        )
        self.about_box.configure(state="normal")
        self.about_box.delete("1.0", "end")
        self.about_box.insert("1.0", info)
        self.about_box.configure(state="disabled")

    # ==================== ОБЩИЕ ДЕЙСТВИЯ ====================
    def _load_file_into(self, textbox: ctk.CTkTextbox, fill_source: bool = False):
        path_str = filedialog.askopenfilename(
            title="Выберите документ",
            filetypes=[
                ("Документы", "*.txt *.pdf *.docx"),
                ("TXT", "*.txt"),
                ("PDF", "*.pdf"),
                ("DOCX", "*.docx"),
            ],
        )
        if not path_str:
            return
        try:
            text = extract_text_from_file(path_str)
            textbox.delete("1.0", "end")
            textbox.insert("1.0", text)
            if fill_source:
                self.plag_source_entry.delete(0, "end")
                self.plag_source_entry.insert(0, Path(path_str).name)
        except Exception as exc:
            messagebox.showerror("Ошибка чтения файла", str(exc))

    def _save_report(self, content: str, prefix: str):
        if not content.strip():
            messagebox.showinfo("Отчёт пуст", "Сначала выполните проверку, чтобы сформировать отчёт.")
            return
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"{prefix}_{timestamp}.txt"
        save_path = filedialog.asksaveasfilename(
            initialdir=str(config.REPORTS_DIR),
            initialfile=default_name,
            defaultextension=".txt",
            filetypes=[("Текстовый отчёт", "*.txt")],
        )
        if not save_path:
            return
        Path(save_path).write_text(content, encoding="utf-8")
        messagebox.showinfo("Сохранено", f"Отчёт сохранён:\n{save_path}")

    # ==================== ЛОГИКА ДЕТЕКТОРА ИИ ====================
    def _start_ai_check(self):
        text = self.ai_textbox.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Пустой текст", "Введите текст или загрузите файл.")
            return
        if not self.ai_detector.is_classifier_available():
            messagebox.showwarning(
                "Модель не обучена",
                "Обученная модель ruBERT пока не найдена.\n\n"
                "Когда подготовите dataset.csv, запустите train.py — "
                "после этого детектор заработает.",
            )
            return

        self.btn_ai_check.configure(state="disabled")
        self.ai_status_label.configure(text="⏳ Анализ фрагментов...")

        def worker():
            try:
                verdict, conf = self.ai_detector.predict_label(text)
                ai_prob = self.ai_detector.predict_proba_ai(text)
                fragments = self.ai_detector.analyze_fragments(text)
                self.after(0, lambda: self._on_ai_check_done(verdict, conf, ai_prob, fragments))
            except Exception as exc:
                self.after(0, lambda: self._on_ai_error(str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _start_full_analysis(self):
        text = self.ai_textbox.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Пустой текст", "Введите текст или загрузите файл.")
            return
        if not self.ai_detector.is_classifier_available():
            messagebox.showwarning(
                "Модель не обучена",
                "Обученная модель ruBERT пока не найдена.\n\n"
                "Сначала запустите train.py, чтобы заработал модуль детекции ИИ.",
            )
            return

        # Синхронизируем текст со вкладкой антиплагиата
        self.plag_textbox.delete("1.0", "end")
        self.plag_textbox.insert("1.0", text)

        self.btn_full_analysis.configure(state="disabled")
        self.btn_ai_check.configure(state="disabled")
        self.btn_plag_check.configure(state="disabled")
        self.ai_status_label.configure(text="⏳ Параллельный анализ (ИИ + Плагиат)...")
        self.plag_status_label.configure(text="⏳ Параллельный анализ (ИИ + Плагиат)...")

        def run_ai():
            try:
                verdict, conf = self.ai_detector.predict_label(text)
                ai_prob = self.ai_detector.predict_proba_ai(text)
                fragments = self.ai_detector.analyze_fragments(text)
                self.after(0, lambda: self._on_ai_check_done(verdict, conf, ai_prob, fragments))
                return verdict, conf
            except Exception as exc:
                self.after(0, lambda: self._on_ai_error(str(exc)))
                return None, None

        def run_plag():
            try:
                result = self.plag_engine.check_text(text)
                self.after(0, lambda: self._on_plag_check_done(result))
                return result
            except Exception as exc:
                self.after(0, lambda: self._on_plag_error(str(exc)))
                return None

        def coordinator():
            ai_res = {}
            plag_res = {}

            def t_ai():
                ai_res["verdict"], ai_res["conf"] = run_ai()

            def t_plag():
                plag_res["data"] = run_plag()

            th1 = threading.Thread(target=t_ai, daemon=True)
            th2 = threading.Thread(target=t_plag, daemon=True)
            th1.start()
            th2.start()
            th1.join()
            th2.join()

            def finish():
                self.btn_full_analysis.configure(state="normal")
                verdict = ai_res.get("verdict")
                conf = ai_res.get("conf")
                pdata = plag_res.get("data")
                if verdict and pdata is not None:
                    messagebox.showinfo(
                        "Полный анализ завершён",
                        f"Детектор ИИ: {verdict} ({conf:.1%})\n"
                        f"Уникальность: {pdata['uniqueness_pct']:.1f}%\n"
                        f"• Прямые совпадения: {pdata['direct_pct']:.1f}%\n"
                        f"• Смысловая близость: {pdata['semantic_pct']:.1f}%\n\n"
                        "Подробные результаты доступны на вкладках «Детектор ИИ» и «Антиплагиат».",
                    )

            self.after(0, finish)

        threading.Thread(target=coordinator, daemon=True).start()

    def _on_ai_check_done(self, verdict, conf, ai_prob, fragments):
        self.btn_ai_check.configure(state="normal")

        total_homoglyphs = sum(item.get("homoglyph_count", 0) for item in fragments)
        total_invisible = sum(item.get("invisible_count", 0) for item in fragments)

        if total_homoglyphs > 0 or total_invisible > 0:
            self.ai_status_label.configure(
                text=f"⚠️ Обфускация: {total_homoglyphs} гомоглиф., {total_invisible} невидим."
            )
        else:
            self.ai_status_label.configure(text="✅ Анализ завершён")

        color = "#ef4444" if verdict == "ИИ" else "#22c55e"
        verdict_text = f"Вердикт: {verdict} ({conf:.1%})"
        if total_homoglyphs > 0 or total_invisible > 0:
            verdict_text += f"  |  ⚠️ Подмена: {total_homoglyphs} гомоглиф., {total_invisible} невидим."
        self.ai_verdict_label.configure(text=verdict_text, text_color=color)
        self.ai_progress.set(ai_prob)
        self.ai_progress.configure(progress_color=color)
        self.ai_prob_label.configure(text=f"{ai_prob:.1%}")

        # Подсветка фрагментов
        self.highlight_text.configure(state="normal")
        self.highlight_text.delete("1.0", "end")
        report_lines = [
            f"ОТЧЁТ ДЕТЕКТОРА ИИ — {datetime.datetime.now().strftime('%d.%m.%Y %H:%M')}",
            f"Итоговый вердикт: {verdict} (уверенность: {conf:.1%}, вероятность ИИ: {ai_prob:.1%})",
        ]
        if total_homoglyphs > 0 or total_invisible > 0:
            report_lines.append(
                f"Обнаружена обфускация: гомоглифы={total_homoglyphs}, невидимые символы={total_invisible}"
            )
        report_lines.append("-" * 60)

        for idx, item in enumerate(fragments, 1):
            self.highlight_text.insert("end", f"[{idx}] ({item['ai_prob']:.0%} ИИ) ", item["risk"])
            frag_start = self.highlight_text.index("end-1c")
            self.highlight_text.insert("end", f"{item['text']}\n\n", item["risk"])

            for pos in item.get("artifact_positions", []):
                self.highlight_text.tag_add(
                    "homoglyph",
                    f"{frag_start}+{pos}c",
                    f"{frag_start}+{pos + 1}c",
                )

            extra = ""
            if item.get("homoglyph_count", 0) > 0 or item.get("invisible_count", 0) > 0:
                extra = (
                    f" [гомоглифы: {item.get('homoglyph_count', 0)}, "
                    f"невидимые: {item.get('invisible_count', 0)}]"
                )
            report_lines.append(f"[{idx}] {item['ai_prob']:.1%} ИИ{extra} | {item['text']}")

        self.highlight_text.configure(state="disabled")
        self.last_ai_report = "\n".join(report_lines)

        # Строим график строго в главном потоке и закрываем предыдущую фигуру
        self._render_chart(fragments)
        self.ai_tabs.set("🎨 Подсветка фрагментов")

    def _render_chart(self, fragments):
        if self.current_fig is not None:
            plt.close(self.current_fig)
            self.current_fig = None
        if self.canvas_widget is not None:
            self.canvas_widget.destroy()
            self.canvas_widget = None

        probs = [f["ai_prob"] for f in fragments]
        colors = [
            "#ef4444" if p >= config.AI_THRESHOLD_HIGH
            else "#f59e0b" if p >= config.AI_THRESHOLD_MED
            else "#22c55e"
            for p in probs
        ]

        fig, ax = plt.subplots(figsize=(7, 3.0), dpi=100)
        fig.patch.set_facecolor("#242424")
        ax.set_facecolor("#1e1e1e")
        ax.bar(range(1, len(probs) + 1), probs, color=colors)
        ax.axhline(config.AI_THRESHOLD_MED, color="white", linestyle="--", linewidth=1, label="Порог 50%")
        ax.set_xlabel("Номер фрагмента", color="white")
        ax.set_ylabel("Вероятность ИИ", color="white")
        ax.set_title("Распределение вероятности ИИ по абзацам", color="white")
        ax.tick_params(colors="white")
        ax.set_ylim(0, 1.05)
        ax.legend(facecolor="#2b2b2b", labelcolor="white")
        fig.tight_layout()

        self.current_fig = fig
        canvas = FigureCanvasTkAgg(fig, master=self.chart_container)
        canvas.draw()
        self.canvas_widget = canvas.get_tk_widget()
        self.canvas_widget.pack(fill="both", expand=True)

    def _start_deep_analysis(self):
        text = self.ai_textbox.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Пустой текст", "Введите текст или загрузите файл.")
            return

        self.btn_ai_deep.configure(state="disabled")
        self.ai_status_label.configure(text="⏳ Считаем статистику и Perplexity...")

        def worker():
            try:
                stats = self.ai_detector.calculate_stats(text)
                ppl = self.ai_detector.calculate_perplexity(text)
                self.after(0, lambda: self._update_metrics_ui(stats, ppl))

                if self.ai_detector.is_classifier_available():
                    self.after(0, lambda: self.ai_status_label.configure(text="⏳ Расчёт LIME (подождите)..."))
                    lime_res = self.ai_detector.explain_with_lime(text)
                    self.after(0, lambda: self._update_lime_ui(lime_res))
                else:
                    self.after(
                        0,
                        lambda: self._set_textbox(
                            self.lime_textbox,
                            "Для расчёта LIME сначала обучите классификатор (запустите train.py).",
                        ),
                    )
                self.after(0, lambda: self._on_deep_done())
            except Exception as exc:
                self.after(0, lambda: self._on_ai_error(str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _update_metrics_ui(self, stats, ppl):
        lines = [
            "📊 СТАТИСТИЧЕСКИЕ И ЯЗЫКОВЫЕ МЕТРИКИ",
            "",
            f"• Символов / слов:            {int(stats['char_count'])} / {int(stats['word_count'])}",
            f"• Предложений:                {int(stats['sent_count'])}",
            f"• Средняя длина предложения:  {stats['avg_sent_len']:.1f} слов",
            f"• Лексическое разнообразие:   {stats['lexical_div']:.2f} (TTR)",
            f"• Burstiness (разброс длины): {stats['burstiness']:.2f}",
            f"• Перплексия (ruGPT3):        {ppl:.2f}",
            "",
            "💡 ИНТЕРПРЕТАЦИЯ:",
        ]
        if ppl > 0:
            if ppl < 35:
                lines.append("• Низкая перплексия — текст очень предсказуем (часто характерно для ИИ).")
            elif ppl > 100:
                lines.append("• Высокая перплексия — текст разнообразен/хаотичен (чаще пишет человек).")
            else:
                lines.append("• Перплексия в среднем диапазоне.")
        else:
            lines.append("• Недостаточно текста для расчёта перплексии.")

        if stats["burstiness"] < 3.0:
            lines.append("• Низкий Burstiness — предложения однородны по длине (возможный признак ИИ).")
        else:
            lines.append("• Высокий Burstiness — ритм и длина предложений варьируются (признак человека).")

        self._set_textbox(self.metrics_textbox, "\n".join(lines))
        self.ai_tabs.set("📊 Метрики и Perplexity")

    def _update_lime_ui(self, results):
        pos = [(w, wt) for w, wt in results if wt > 0]
        neg = [(w, wt) for w, wt in results if wt <= 0]

        lines = ["🧠 ВКЛАД СЛОВ В РЕШЕНИЕ КЛАССИФИКАТОРА (LIME)", ""]
        lines.append("Повышают вероятность ИИ:")
        if pos:
            for w, wt in pos:
                lines.append(f"  + «{w}»  (+{wt * 100:.1f}%)")
        else:
            lines.append("  (нет значимых слов)")

        lines.append("\nПонижают вероятность ИИ (в сторону человека):")
        if neg:
            for w, wt in neg:
                lines.append(f"  - «{w}»  ({wt * 100:.1f}%)")
        else:
            lines.append("  (нет значимых слов)")

        self._set_textbox(self.lime_textbox, "\n".join(lines))

    def _on_deep_done(self):
        self.btn_ai_deep.configure(state="normal")
        self.ai_status_label.configure(text="✅ Глубокий анализ готов")

    def _on_ai_error(self, msg: str):
        self.btn_ai_check.configure(state="normal")
        self.btn_ai_deep.configure(state="normal")
        self.btn_full_analysis.configure(state="normal")
        self.ai_status_label.configure(text="❌ Ошибка")
        messagebox.showerror("Ошибка анализа", msg)

    def _clear_ai_page(self):
        self.ai_textbox.delete("1.0", "end")
        self.ai_verdict_label.configure(text="Вердикт: —", text_color=("gray10", "gray90"))
        self.ai_progress.set(0)
        self.ai_prob_label.configure(text="0.0%")
        self.ai_status_label.configure(text="Готов к анализу")
        self.highlight_text.configure(state="normal")
        self.highlight_text.delete("1.0", "end")
        self.highlight_text.configure(state="disabled")
        self._set_textbox(self.metrics_textbox, "")
        self._set_textbox(self.lime_textbox, "")
        if self.current_fig is not None:
            plt.close(self.current_fig)
            self.current_fig = None
        if self.canvas_widget is not None:
            self.canvas_widget.destroy()
            self.canvas_widget = None
        self.last_ai_report = ""

    # ==================== ЛОГИКА АНТИПЛАГИАТА ====================
    def _start_add_to_db(self):
        text = self.plag_textbox.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Пустой текст", "Введите текст или загрузите файл.")
            return
        source = self.plag_source_entry.get().strip() or "Без названия"
        self.btn_plag_add.configure(state="disabled")
        self.plag_status_label.configure(text="⏳ Индексация в FAISS и SQLite...")

        def worker():
            try:
                added = self.plag_engine.add_document(text, source=source)
                self.after(0, lambda: self._on_add_done(added, source))
            except Exception as exc:
                self.after(0, lambda: self._on_plag_error(str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_add_done(self, added: int, source: str):
        self.btn_plag_add.configure(state="normal")
        self.plag_status_label.configure(text=f"✅ Добавлено {added} предложений из «{source}»")
        self._update_status_badge()

    def _start_plag_check(self):
        text = self.plag_textbox.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Пустой текст", "Введите текст или загрузите файл.")
            return
        self.btn_plag_check.configure(state="disabled")
        self.plag_status_label.configure(text="⏳ Поиск заимствований...")

        def worker():
            try:
                result = self.plag_engine.check_text(text)
                self.after(0, lambda: self._on_plag_check_done(result))
            except Exception as exc:
                self.after(0, lambda: self._on_plag_error(str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_plag_check_done(self, result):
        self.btn_plag_check.configure(state="normal")
        matches = result["matches"]
        total = result["total_sentences"]
        uniq = result["uniqueness_pct"]
        direct_cnt = result["direct_count"]
        direct_pct = result["direct_pct"]
        sem_cnt = result["semantic_count"]
        sem_pct = result["semantic_pct"]
        sem_chain = result["semantic_chain_count"]

        if not matches:
            report = (
                f"ОТЧЁТ АНТИПЛАГИАТА — {datetime.datetime.now().strftime('%d.%m.%Y %H:%M')}\n"
                f"Уникальность: {uniq:.1f}% (проверено предложений: {total})\n"
                "✅ Заимствования не обнаружены — текст уникален относительно локальной базы."
            )
            self.plag_status_label.configure(text=f"✅ Уникальность: {uniq:.1f}% (совпадений нет)")
        else:
            lines = [
                f"ОТЧЁТ АНТИПЛАГИАТА — {datetime.datetime.now().strftime('%d.%m.%Y %H:%M')}",
                f"Итоговая уникальность: {uniq:.1f}% (проверено предложений: {total})",
                f"• Прямые совпадения:   {direct_cnt} ({direct_pct:.1f}%)",
                f"• Смысловая близость:  {sem_cnt} ({sem_pct:.1f}%), из них в цепочках: {sem_chain}",
                "=" * 60,
            ]
            for i, m in enumerate(matches, 1):
                chain_tag = " | 🔗 Цепочка (подряд)" if m.get("in_chain") else ""
                obf = ""
                if m.get("homoglyph_count", 0) > 0 or m.get("invisible_count", 0) > 0:
                    obf = (
                        f" | ⚠️ Подмена: {m.get('homoglyph_count', 0)} гомоглиф., "
                        f"{m.get('invisible_count', 0)} невидим."
                    )
                lines.append(
                    f"\n[{i}] {m['match_type']} | Источник: {m['source']}{chain_tag}{obf}\n"
                    f"    Гибридная оценка: {m['hybrid_score']:.1%} "
                    f"(семантика: {m['semantic_score']:.1%}, шинглы: {m['lexical_score']:.1%})\n"
                    f"    Фрагмент: «{m['sentence']}»\n"
                    f"    Оригинал: «{m['matched_text']}»"
                )
            report = "\n".join(lines)
            self.plag_status_label.configure(
                text=f"⚠️ Уникальность: {uniq:.1f}% | Прямые: {direct_pct:.1f}% | Смысл: {sem_pct:.1f}%"
            )

        self.last_plag_report = report
        self._set_textbox(self.plag_result_box, report)

    def _on_plag_error(self, msg: str):
        self.btn_plag_add.configure(state="normal")
        self.btn_plag_check.configure(state="normal")
        self.btn_full_analysis.configure(state="normal")
        self.plag_status_label.configure(text="❌ Ошибка")
        messagebox.showerror("Ошибка антиплагиата", msg)

    def _clear_plag_page(self):
        self.plag_textbox.delete("1.0", "end")
        self._set_textbox(self.plag_result_box, "")
        self.plag_source_entry.delete(0, "end")
        self.plag_status_label.configure(text="Результаты проверки:")
        self.last_plag_report = ""

    @staticmethod
    def _set_textbox(widget: ctk.CTkTextbox, text: str):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")


if __name__ == "__main__":
    app = TextGuardApp()
    app.mainloop()