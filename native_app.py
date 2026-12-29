"""100% Native Qt 6 (PySide6) Desktop Application for Book Translator (EPUB, PDF, MOBI/AZW3)."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import html
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Optional

from PySide6.QtCore import QEvent, QObject, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QDragEnterEvent, QDropEvent, QIcon, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app_paths import get_asset_path, get_data_dir, get_default_output_dir, get_settings_path
from book_analyzer import analyze_book, auto_generate_book_glossary, classify_terms_with_llm
from glossary import Glossary, GlossaryEntry, load_book_glossary, save_book_glossary
from job_store import JobStore, compute_file_hash
from mobi_processor import add_book_to_calibre, find_calibredb, find_ebook_convert
from pipeline import SUPPORTED_EXTENSIONS, export_partial, extract_preview_snippet, list_book_units, translate_book
from providers import (
    ProviderProfile,
    discover_local_servers,
    get_profile_by_id,
    get_profile_models,
    is_local_profile,
    is_ollama_profile,
    load_profiles,
    reset_default_profiles,
    save_profiles,
)
from qa import check_segment, run_qa_batch
from section_classifier import section_icon
from translator_engine import (
    BaseTranslator,
    CacheOnlyTranslator,
    GoogleBatchTranslator,
    HybridTranslator,
    LMStudioTranslator,
    OllamaTranslator,
    OpenAICompatibleTranslator,
    TranslationCache,
    TranslationCancelled,
    build_translator,
    register_log_listener,
    unregister_log_listener,
)
from ui.dialogs import (
    BookGlossaryDialog,
    PreviewDialog,
    ProviderConfigDialog,
    QAInspectionDialog,
)
from ui.theme import (
    DARK_STYLESHEET,
    FlowLayout,
    _NoWheelEventFilter,
    apply_dark_palette,
    format_duration,
    format_reader_html,
    install_no_wheel_filters,
    make_combo_responsive,
    resolve_clean_output_path,
    sanitize_output_stem,
)
from ui.workers import (
    AIClassifyWorker,
    BookAnalysisWorker,
    CalibreAddWorker,
    EstimateWorker,
    FetchModelsWorker,
    OllamaPullWorker,
    PartialExportWorker,
    PreviewWorker,
    QARetranslateWorker,
    StatusWorker,
    TranslationWorker,
    _build_translator_from_settings,
)

APP_DIR = get_data_dir()
DEFAULT_OUTPUT_DIR = get_default_output_dir()
SETTINGS_PATH = get_settings_path()


def load_settings() -> dict[str, Any]:
    data: dict[str, Any] = {"output_dir": DEFAULT_OUTPUT_DIR}
    if os.path.exists(SETTINGS_PATH):
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                data.update(loaded)
        except Exception:
            pass
    if not data.get("output_dir"):
        data["output_dir"] = DEFAULT_OUTPUT_DIR
    return data


def save_settings(updates: dict[str, Any]) -> None:
    data = load_settings()
    data.update(updates)
    try:
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def is_likely_already_translated(path: str) -> tuple[bool, str]:
    """Detect whether the selected input file appears to be an already-translated export."""
    if not path:
        return False, ""
    base = os.path.basename(path)
    stem, _ = os.path.splitext(base)
    if re.search(r"(_traduzido|_parcial|_pt[-_]?br)(_cap\d+-\d+)?$", stem, re.IGNORECASE):
        return True, f"O nome do arquivo '{base}' indica que ele já foi traduzido ou exportado parcialmente."
    try:
        out_dir = os.path.abspath(DEFAULT_OUTPUT_DIR)
        parent = os.path.abspath(os.path.dirname(path))
        if os.path.commonpath([out_dir, parent]) == out_dir:
            return True, "Este arquivo está dentro da pasta de saída de livros traduzidos."
    except Exception:
        pass
    return False, ""


class DropZoneFrame(QFrame):
    file_dropped = Signal(str)
    files_dropped = Signal(list)
    clicked = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("dropZone")
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    ext = os.path.splitext(url.toLocalFile())[1].lower()
                    if ext in SUPPORTED_EXTENSIONS:
                        self.setProperty("dragActive", True)
                        self.style().unpolish(self)
                        self.style().polish(self)
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self.setProperty("dragActive", False)
        self.style().unpolish(self)
        self.style().polish(self)

    def dropEvent(self, event: QDropEvent) -> None:
        self.setProperty("dragActive", False)
        self.style().unpolish(self)
        self.style().polish(self)
        valid_files: list[str] = []
        for url in event.mimeData().urls():
            if url.isLocalFile():
                fpath = url.toLocalFile()
                if os.path.splitext(fpath)[1].lower() in SUPPORTED_EXTENSIONS:
                    valid_files.append(fpath)
        if valid_files:
            event.acceptProposedAction()
            if len(valid_files) == 1:
                self.file_dropped.emit(valid_files[0])
            else:
                self.files_dropped.emit(valid_files)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("TradutorNativo — EPUB, PDF, MOBI e AZW3")
        icon_path = get_asset_path("app_icon.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        self.resize(1000, 840)
        self.setMinimumSize(680, 560)
        self.setAcceptDrops(True)
        app_inst = QApplication.instance()
        if isinstance(app_inst, QApplication):
            apply_dark_palette(app_inst)

        self.cache = TranslationCache()
        self.job_store = JobStore(self.cache.db_path)
        self.selected_input_path: Optional[str] = None
        self.last_output_path: Optional[str] = None
        self.ollama_models: list[str] = []
        self.lmstudio_models: list[str] = []
        self.status_worker: Optional[StatusWorker] = None
        self.pull_worker: Optional[OllamaPullWorker] = None
        self.trans_worker: Optional[TranslationWorker] = None
        self._qa_worker: Optional[QARetranslateWorker] = None
        self._partial_worker: Optional[PartialExportWorker] = None
        self._calibre_worker: Optional[CalibreAddWorker] = None
        self._estimate_worker: Optional[EstimateWorker] = None
        self.trans_started_at: float = 0.0
        self._qa_problematic_segments: list[dict] = []
        self._qa_affected_chapters: list[int] = []
        self._qa_current_job_id: Optional[str] = None
        self._active_glossary: Optional[Glossary] = None
        self._last_run_settings: Optional[dict[str, Any]] = None
        self._book_units: list[dict] = []
        self._batch_queue: list[str] = []
        self._batch_index: int = 0
        self._batch_running: bool = False
        self._batch_results: list[tuple[str, str]] = []
        self._shared_queue_glossary: Optional[Glossary] = None

        # UI decoupling buffer (T3.5)
        self._log_queue: deque[str] = deque()
        self._progress_queue: deque[tuple[int, int, str]] = deque()
        self.ui_update_timer = QTimer(self)
        self.ui_update_timer.setInterval(100)
        self.ui_update_timer.timeout.connect(self._drain_ui_queues)
        self.ui_update_timer.start()

        # Reader state (T3.2, T3.3)
        self._selected_file_hash: Optional[str] = None
        self._reader_chapters: list[dict] = []
        self._current_reader_job_id: Optional[str] = None
        self._current_reader_chapter: int = 0
        self._current_reader_segments: list[dict] = []
        self._loading_reader: bool = False
        self._reader_font_size: int = 15
        self._initializing: bool = True
        self.reader_refresh_timer = QTimer(self)
        self.reader_refresh_timer.setInterval(1000)
        self.reader_refresh_timer.timeout.connect(self._on_reader_timer_tick)
        self.reader_refresh_timer.start()

        self._build_ui()
        install_no_wheel_filters(self)
        self._load_saved_settings()
        self._refresh_recent_books()
        self._on_engine_changed()
        self._restore_saved_provider()
        self._initializing = False
        self._sync_preset_buttons()
        self._update_preset_summary()
        self.refresh_status()

    def _build_ui(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.main_scroll = scroll
        container = QWidget()
        container.setObjectName("scrollContent")
        root_layout = QVBoxLayout(container)
        root_layout.setContentsMargins(16, 12, 16, 18)
        root_layout.setSpacing(10)

        # Header Card
        header_card = QFrame()
        header_card.setObjectName("headerCard")
        header_row = QHBoxLayout(header_card)
        header_row.setContentsMargins(14, 10, 14, 10)
        header_row.setSpacing(12)

        self.lbl_logo = QLabel()
        self.lbl_logo.setFixedSize(44, 44)
        logo_path = get_asset_path("logo.png")
        if os.path.exists(logo_path):
            pix = QPixmap(logo_path)
            if not pix.isNull():
                self.lbl_logo.setPixmap(
                    pix.scaled(
                        44,
                        44,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
        header_row.addWidget(self.lbl_logo)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_line = QHBoxLayout()
        title_line.setSpacing(8)
        title_lbl = QLabel("TradutorNativo")
        title_lbl.setObjectName("titleLabel")
        self.version_badge = QLabel("v2.2")
        self.version_badge.setObjectName("versionBadge")
        title_line.addWidget(title_lbl)
        title_line.addWidget(self.version_badge)
        title_line.addStretch(1)

        sub_lbl = QLabel(
            "Tradução de Livros EPUB, PDF, MOBI e AZW3 • Google 4x Paralelo, IA em Nuvem & IA Local"
        )
        sub_lbl.setObjectName("subtitleLabel")
        sub_lbl.setWordWrap(True)
        sub_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        title_col.addLayout(title_line)
        title_col.addWidget(sub_lbl)
        header_row.addLayout(title_col, 1)

        self.btn_open_out_top = QPushButton("Abrir Pasta de Saída")
        self.btn_open_out_top.clicked.connect(lambda: self._open_in_explorer(self.output_dir_edit.text().strip()))
        header_row.addWidget(self.btn_open_out_top)
        root_layout.addWidget(header_card)

        # Status Group (Unified Local AI + Calibre + Cache + Collapsible Ollama Pull)
        status_group = QGroupBox("Status do Sistema && IA Local")
        status_layout = QVBoxLayout(status_group)
        status_layout.setSpacing(8)

        badges_row = FlowLayout(h_spacing=8, v_spacing=8)
        self.lbl_local_ai_badge = QLabel("● IA Local: verificando...")
        self.lbl_local_ai_badge.setProperty("class", "badge")
        self.lbl_calibre_badge = QLabel("● Calibre: verificando...")
        self.lbl_calibre_badge.setProperty("class", "badge")
        self.lbl_cache_badge = QLabel("Cache: 0 segmentos")
        self.lbl_cache_badge.setProperty("class", "badge")

        badges_row.addWidget(self.lbl_local_ai_badge)
        badges_row.addWidget(self.lbl_calibre_badge)
        badges_row.addWidget(self.lbl_cache_badge)

        self.btn_refresh = QPushButton("Atualizar Status")
        self.btn_refresh.clicked.connect(self.refresh_status)
        self.btn_clear_cache = QPushButton("Limpar Cache")
        self.btn_clear_cache.clicked.connect(self._clear_cache)
        self.btn_toggle_ollama_pull = QPushButton("⬇ Baixar no Ollama ▸")
        self.btn_toggle_ollama_pull.setCheckable(True)
        self.btn_toggle_ollama_pull.setChecked(False)
        self.btn_toggle_ollama_pull.setProperty("collapsibleToggle", True)
        self.btn_toggle_ollama_pull.toggled.connect(self._on_toggle_ollama_pull)
        badges_row.addWidget(self.btn_refresh)
        badges_row.addWidget(self.btn_clear_cache)
        badges_row.addWidget(self.btn_toggle_ollama_pull)
        status_layout.addLayout(badges_row)

        self.ollama_pull_panel = QFrame()
        self.ollama_pull_panel.setObjectName("ollamaPullPanel")
        urls_grid = QGridLayout(self.ollama_pull_panel)
        urls_grid.setContentsMargins(10, 10, 10, 10)
        urls_grid.setHorizontalSpacing(8)
        urls_grid.setVerticalSpacing(6)
        urls_grid.setColumnStretch(1, 1)
        urls_grid.addWidget(QLabel("Baixar no Ollama:"), 0, 0)
        self.pull_combo = QComboBox()
        make_combo_responsive(self.pull_combo, min_chars=6)
        self.pull_combo.addItem("gemma3:4b (Recomendado RTX 3050 ~3.3 GB)", "gemma3:4b")
        self.pull_combo.addItem("qwen2.5:7b (Máxima qualidade ~4.7 GB)", "qwen2.5:7b")
        self.pull_combo.addItem("llama3.2:3b (Ultra leve ~2.0 GB)", "llama3.2:3b")
        urls_grid.addWidget(self.pull_combo, 0, 1, 1, 2)

        self.btn_pull = QPushButton("Baixar Modelo")
        self.btn_pull.clicked.connect(self._pull_ollama_model)
        urls_grid.addWidget(self.btn_pull, 0, 3)

        self.lbl_pull_status = QLabel("URLs dos servidores locais (Ollama/LM Studio) configuráveis em 'Editar Perfis...'.")
        self.lbl_pull_status.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.lbl_pull_status.setWordWrap(True)
        urls_grid.addWidget(self.lbl_pull_status, 1, 0, 1, 4)
        self.ollama_pull_panel.hide()
        status_layout.addWidget(self.ollama_pull_panel)
        root_layout.addWidget(status_group)

        # File Selection Group
        file_group = QGroupBox("1. Arquivo do Livro")
        file_layout = QVBoxLayout(file_group)
        file_layout.setSpacing(8)
        self.drop_zone = DropZoneFrame()
        self.drop_zone.setMinimumHeight(68)
        dz_layout = QVBoxLayout(self.drop_zone)
        dz_layout.setContentsMargins(10, 8, 10, 8)
        dz_layout.setSpacing(4)
        self.lbl_drop_title = QLabel("Arraste seu livro (.epub, .pdf, .mobi, .azw3) aqui ou clique para escolher")
        self.lbl_drop_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_drop_title.setWordWrap(True)
        self.lbl_drop_title.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.lbl_drop_title.setStyleSheet("font-weight: 600; font-size: 14px; color: #e2e8f0;")
        self.lbl_selected_file = QLabel("Nenhum arquivo selecionado")
        self.lbl_selected_file.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_selected_file.setWordWrap(True)
        self.lbl_selected_file.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.lbl_selected_file.setStyleSheet("color: #38bdf8; font-weight: 600;")
        dz_layout.addWidget(self.lbl_drop_title)
        dz_layout.addWidget(self.lbl_selected_file)

        self.drop_zone.file_dropped.connect(self._set_input_file)
        self.drop_zone.files_dropped.connect(self._on_multiple_files_dropped)
        self.drop_zone.clicked.connect(self._browse_input_file)
        file_layout.addWidget(self.drop_zone)

        # Recent Books History + Batch Queue controls
        recent_row = QHBoxLayout()
        recent_row.setSpacing(6)
        recent_row.addWidget(QLabel("Recentes:"))
        self.recent_books_combo = QComboBox()
        make_combo_responsive(self.recent_books_combo, min_chars=6)
        self.btn_load_recent = QPushButton("Carregar")
        self.btn_load_recent.setToolTip("Carregar o livro recente selecionado")
        self.btn_load_recent.clicked.connect(lambda: self._load_selected_recent(open_reader=False))
        self.btn_read_recent = QPushButton("Leitor")
        self.btn_read_recent.setToolTip("Abrir o livro recente diretamente na aba Leitor ao Vivo")
        self.btn_read_recent.clicked.connect(lambda: self._load_selected_recent(open_reader=True))
        self.btn_add_queue = QPushButton("+ Fila")
        self.btn_add_queue.setToolTip("Adicionar vários livros (ex.: volumes de uma série) para traduzir em sequência")
        self.btn_add_queue.clicked.connect(self._add_files_to_queue)
        recent_row.addWidget(self.recent_books_combo, 1)
        recent_row.addWidget(self.btn_load_recent)
        recent_row.addWidget(self.btn_read_recent)
        recent_row.addWidget(self.btn_add_queue)
        file_layout.addLayout(recent_row)

        self.queue_container = QWidget()
        queue_layout = QVBoxLayout(self.queue_container)
        queue_layout.setContentsMargins(0, 4, 0, 0)
        queue_layout.setSpacing(6)
        q_header = FlowLayout(h_spacing=8, v_spacing=6)
        self.lbl_queue_title = QLabel("<b>Fila de Livros (0):</b>")
        self.chk_share_queue_glossary = QCheckBox("Compartilhar glossário da série na fila")
        self.chk_share_queue_glossary.setChecked(True)
        self.btn_remove_queue = QPushButton("Remover")
        self.btn_remove_queue.clicked.connect(self._remove_selected_from_queue)
        self.btn_clear_queue = QPushButton("Limpar Fila")
        self.btn_clear_queue.clicked.connect(self._clear_queue)
        q_header.addWidget(self.lbl_queue_title)
        q_header.addWidget(self.chk_share_queue_glossary)
        q_header.addWidget(self.btn_remove_queue)
        q_header.addWidget(self.btn_clear_queue)
        queue_layout.addLayout(q_header)

        self.queue_list = QListWidget()
        self.queue_list.setMaximumHeight(110)
        queue_layout.addWidget(self.queue_list)
        self.queue_container.hide()
        file_layout.addWidget(self.queue_container)

        self.file_warning_banner = QFrame()
        self.file_warning_banner.setObjectName("fileWarningBanner")
        warn_layout = QHBoxLayout(self.file_warning_banner)
        warn_layout.setContentsMargins(10, 6, 10, 6)
        self.lbl_file_warning = QLabel("")
        self.lbl_file_warning.setWordWrap(True)
        self.lbl_file_warning.setStyleSheet("color: #fde68a; font-weight: 600; font-size: 12px;")
        warn_layout.addWidget(self.lbl_file_warning)
        self.file_warning_banner.hide()
        file_layout.addWidget(self.file_warning_banner)

        root_layout.addWidget(file_group)

        # Translation Mode & Quick Start Group
        cfg_group = QGroupBox("2. Modo Rápido && Tradução")
        cfg_root = QVBoxLayout(cfg_group)
        cfg_root.setSpacing(10)

        # 1-Click Quick Mode Presets
        presets_row = FlowLayout(h_spacing=8, v_spacing=8)
        self.preset_group = QButtonGroup(self)
        self.preset_group.setExclusive(True)

        self.btn_preset_cloud = QPushButton("✨ Melhor Qualidade (IA Nuvem)")
        self.btn_preset_cloud.setCheckable(True)
        self.btn_preset_cloud.setProperty("presetCard", True)
        self.btn_preset_cloud.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_preset_cloud.setToolTip(
            "Usa IA em Nuvem (Gemini/Groq/OpenRouter) com Editorial PT-BR, Glossário Auto, Sem Watermarks, Auto-QA e Contexto"
        )
        self.btn_preset_cloud.clicked.connect(lambda: self._apply_preset("cloud"))

        self.btn_preset_google = QPushButton("⚡ Rápido e Grátis (Google)")
        self.btn_preset_google.setCheckable(True)
        self.btn_preset_google.setProperty("presetCard", True)
        self.btn_preset_google.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_preset_google.setToolTip(
            "Usa Google 4x Paralelo gratuito com Editorial PT-BR, Glossário Auto e Remoção de Watermarks"
        )
        self.btn_preset_google.clicked.connect(lambda: self._apply_preset("google"))

        self.btn_preset_local = QPushButton("🏠 100% Local (Offline)")
        self.btn_preset_local.setCheckable(True)
        self.btn_preset_local.setProperty("presetCard", True)
        self.btn_preset_local.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_preset_local.setToolTip(
            "Usa IA Local (Ollama / LM Studio) 100% offline com os melhores padrões locais"
        )
        self.btn_preset_local.clicked.connect(lambda: self._apply_preset("local"))

        self.btn_preset_hybrid = QPushButton("⚖️ Híbrido (Google + IA)")
        self.btn_preset_hybrid.setCheckable(True)
        self.btn_preset_hybrid.setProperty("presetCard", True)
        self.btn_preset_hybrid.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_preset_hybrid.setToolTip(
            "Combina tradução rápida do Google com revisão literária por IA"
        )
        self.btn_preset_hybrid.clicked.connect(lambda: self._apply_preset("hybrid"))

        for btn in (
            self.btn_preset_cloud,
            self.btn_preset_google,
            self.btn_preset_local,
            self.btn_preset_hybrid,
        ):
            self.preset_group.addButton(btn)
            presets_row.addWidget(btn)
        cfg_root.addLayout(presets_row)

        # Smart 1-line summary
        self.lbl_preset_summary = QLabel("")
        self.lbl_preset_summary.setObjectName("presetSummaryLabel")
        self.lbl_preset_summary.setWordWrap(True)
        cfg_root.addWidget(self.lbl_preset_summary)

        # Essential controls (Provider/Model when relevant + Languages)
        essential_grid = QGridLayout()
        essential_grid.setHorizontalSpacing(10)
        essential_grid.setVerticalSpacing(8)
        essential_grid.setColumnStretch(0, 0)
        essential_grid.setColumnStretch(1, 1)

        self.lbl_provider = QLabel("Perfil:")
        self.lbl_provider.hide()
        essential_grid.addWidget(self.lbl_provider, 0, 0)

        self.provider_row = QHBoxLayout()
        self.provider_row.setContentsMargins(0, 0, 0, 0)
        self.provider_combo = QComboBox()
        make_combo_responsive(self.provider_combo, min_chars=6)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        self.btn_edit_providers = QPushButton("Editar Perfis...")
        self.btn_edit_providers.clicked.connect(self._open_provider_dialog)
        self.provider_row.addWidget(self.provider_combo, 1)
        self.provider_row.addWidget(self.btn_edit_providers)
        self.provider_widget = QWidget()
        self.provider_widget.setLayout(self.provider_row)
        self.provider_widget.hide()
        essential_grid.addWidget(self.provider_widget, 0, 1)

        self.lbl_model = QLabel("Modelo Local:")
        self.lbl_model.hide()
        essential_grid.addWidget(self.lbl_model, 1, 0)
        local_model_row = QHBoxLayout()
        local_model_row.setContentsMargins(0, 0, 0, 0)
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        make_combo_responsive(self.model_combo, min_chars=6)
        self.model_combo.currentTextChanged.connect(lambda _t: self._update_preset_summary())
        self.btn_refresh_local_models = QPushButton("↻")
        self.btn_refresh_local_models.setToolTip("Atualizar lista de modelos locais disponíveis")
        self.btn_refresh_local_models.setFixedWidth(36)
        self.btn_refresh_local_models.clicked.connect(self.refresh_status)
        local_model_row.addWidget(self.model_combo, 1)
        local_model_row.addWidget(self.btn_refresh_local_models)
        self.local_model_widget = QWidget()
        self.local_model_widget.setLayout(local_model_row)
        self.local_model_widget.hide()
        essential_grid.addWidget(self.local_model_widget, 1, 1)

        essential_grid.addWidget(QLabel("Idiomas:"), 2, 0)
        langs_row = QHBoxLayout()
        langs_row.setSpacing(8)
        self.source_combo = QComboBox()
        make_combo_responsive(self.source_combo, min_chars=6)
        for label, val in [
            ("Detectar automaticamente", "auto"),
            ("Inglês (English)", "English"),
            ("Espanhol (Spanish)", "Spanish"),
            ("Francês (French)", "French"),
            ("Alemão (German)", "German"),
            ("Italiano (Italian)", "Italian"),
            ("Japonês (Japanese)", "Japanese"),
            ("Chinês (Chinese)", "Chinese"),
            ("Coreano (Korean)", "Korean"),
            ("Russo (Russian)", "Russian"),
        ]:
            self.source_combo.addItem(label, val)
        self.source_combo.currentIndexChanged.connect(self._on_lang_changed)

        self.target_combo = QComboBox()
        make_combo_responsive(self.target_combo, min_chars=6)
        for label, val in [
            ("Português (Brasil)", "Português do Brasil"),
            ("Inglês (English)", "English"),
            ("Espanhol (Spanish)", "Spanish"),
            ("Francês (French)", "French"),
            ("Alemão (German)", "German"),
            ("Italiano (Italian)", "Italian"),
        ]:
            self.target_combo.addItem(label, val)
        self.target_combo.currentIndexChanged.connect(self._on_lang_changed)

        langs_row.addWidget(self.source_combo, 1)
        langs_row.addWidget(QLabel("→"))
        langs_row.addWidget(self.target_combo, 1)
        essential_grid.addLayout(langs_row, 2, 1)
        cfg_root.addLayout(essential_grid)

        # Primary Action Row (Always visible above the fold)
        btn_start_row = FlowLayout(h_spacing=8, v_spacing=8)
        self.btn_start = QPushButton("🚀 Traduzir Livro")
        self.btn_start.setObjectName("btnPrimary")
        self.btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_start.clicked.connect(self._start_translation)
        self.btn_preview = QPushButton("Testar 1 Parágrafo (Preview)")
        self.btn_preview.clicked.connect(self._start_preview)
        self.btn_estimate = QPushButton("Estimar Tokens / Cache")
        self.btn_estimate.setToolTip("Calcula blocos já em cache, blocos pendentes e estimativa de tokens/requisições")
        self.btn_estimate.clicked.connect(self._start_estimate)
        btn_start_row.addWidget(self.btn_start)
        btn_start_row.addWidget(self.btn_preview)
        btn_start_row.addWidget(self.btn_estimate)
        cfg_root.addLayout(btn_start_row)

        # Collapsible Advanced Options
        self.btn_toggle_advanced = QPushButton("⚙ Personalizar Opções Avançadas ▸")
        self.btn_toggle_advanced.setCheckable(True)
        self.btn_toggle_advanced.setChecked(False)
        self.btn_toggle_advanced.setProperty("collapsibleToggle", True)
        self.btn_toggle_advanced.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_advanced.toggled.connect(self._on_toggle_advanced)
        cfg_root.addWidget(self.btn_toggle_advanced)

        self.advanced_panel = QFrame()
        self.advanced_panel.setObjectName("advancedPanel")
        cfg_grid = QGridLayout(self.advanced_panel)
        cfg_grid.setContentsMargins(12, 12, 12, 12)
        cfg_grid.setHorizontalSpacing(10)
        cfg_grid.setVerticalSpacing(10)
        cfg_grid.setColumnStretch(0, 0)
        cfg_grid.setColumnStretch(1, 1)

        cfg_grid.addWidget(QLabel("Motor:"), 0, 0)
        self.engine_combo = QComboBox()
        make_combo_responsive(self.engine_combo, min_chars=6)
        self.engine_combo.addItem("Google Translate (Gratuito — 4x Paralelo)", "google")
        self.engine_combo.addItem("IA em Nuvem (Gemini, Groq, OpenRouter...)", "openai_compat")
        self.engine_combo.addItem("IA Local (Ollama, LM Studio e servidores /v1)", "local_llm")
        self.engine_combo.addItem("Híbrido (Google Rápido + Revisão IA)", "hybrid")
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        cfg_grid.addWidget(self.engine_combo, 0, 1)

        self.lbl_mobi = QLabel("Saída MOBI/AZW3:")
        cfg_grid.addWidget(self.lbl_mobi, 1, 0)
        self.mobi_combo = QComboBox()
        make_combo_responsive(self.mobi_combo, min_chars=6)
        self.mobi_combo.addItem("Manter .mobi (via Calibre)", "mobi")
        self.mobi_combo.addItem("Gerar .epub (estrutura mais fiel)", "epub")
        self.mobi_combo.addItem("Gerar .azw3 (via Calibre)", "azw3")
        cfg_grid.addWidget(self.mobi_combo, 1, 1)
        self.lbl_mobi.hide()
        self.mobi_combo.hide()

        opt_row = FlowLayout(h_spacing=14, v_spacing=6)
        self.editorial_chk = QCheckBox("Editorial PT-BR (travessões)")
        self.editorial_chk.setChecked(True)
        self.editorial_chk.setToolTip("Converte diálogos entre aspas para travessão e normaliza reticências/espaços")
        self.editorial_chk.toggled.connect(lambda v: self._on_option_toggled("editorial_ptbr", v))

        self.auto_glossary_chk = QCheckBox("Glossário automático pré-tradução")
        self.auto_glossary_chk.setChecked(True)
        self.auto_glossary_chk.setToolTip(
            "Analisa o livro e cria um glossário consistente automaticamente antes da tradução se o livro ainda não tiver um"
        )
        self.auto_glossary_chk.toggled.connect(lambda v: self._on_option_toggled("auto_glossary", v))

        self.chk_skip_non_narrative = QCheckBox("Pular pré/pós-textuais (Capa, Sumário)")
        self.chk_skip_non_narrative.setToolTip("Pula Capa, Folha de Rosto, Ficha Catalográfica, Copyright e Sumário")
        self.chk_skip_non_narrative.setChecked(True)
        self.chk_skip_non_narrative.toggled.connect(self._on_skip_non_narrative_toggled)

        self.strip_watermarks_chk = QCheckBox("Remover watermarks/propagandas")
        self.strip_watermarks_chk.setChecked(True)
        self.strip_watermarks_chk.setToolTip(
            "Remove marcas d'água e propagandas de sites piratas antes e depois da tradução"
        )
        self.strip_watermarks_chk.toggled.connect(lambda v: self._on_option_toggled("strip_watermarks", v))

        self.auto_qa_chk = QCheckBox("Auto-QA pós-tradução")
        self.auto_qa_chk.setChecked(True)
        self.auto_qa_chk.setToolTip(
            "Corrige automaticamente problemas detectados pelo QA após finalizar a tradução"
        )
        self.auto_qa_chk.toggled.connect(lambda v: self._on_option_toggled("auto_qa_fix", v))

        self.context_chk = QCheckBox("Contexto entre lotes (LLMs)")
        self.context_chk.setChecked(True)
        self.context_chk.toggled.connect(lambda v: self._on_option_toggled("use_context", v))

        self.bilingual_check = QCheckBox("Modo Bilíngue")
        self.bilingual_check.setToolTip("Mantém o texto original acima de cada parágrafo traduzido")
        self.bilingual_check.toggled.connect(lambda _v: self._update_preset_summary())

        opt_row.addWidget(self.editorial_chk)
        opt_row.addWidget(self.auto_glossary_chk)
        opt_row.addWidget(self.chk_skip_non_narrative)
        opt_row.addWidget(self.strip_watermarks_chk)
        opt_row.addWidget(self.auto_qa_chk)
        opt_row.addWidget(self.context_chk)
        opt_row.addWidget(self.bilingual_check)
        cfg_grid.addLayout(opt_row, 2, 0, 1, 2)

        self.lbl_glossary = QLabel("Glossário:")
        cfg_grid.addWidget(self.lbl_glossary, 3, 0, Qt.AlignmentFlag.AlignTop)
        gloss_row = QHBoxLayout()
        self.glossary_edit = QPlainTextEdit()
        self.glossary_edit.setMaximumHeight(64)
        self.glossary_edit.setPlaceholderText(
            "Ex.: Não traduza nomes próprios como 'Li Ximing'. Traduza 'Dharma Artifact' como 'Artefato do Dharma'."
        )
        gloss_row.addWidget(self.glossary_edit, 1)
        self.btn_manage_glossary = QPushButton("Gerenciar Termos\ndo Livro...")
        self.btn_manage_glossary.setToolTip("Abrir painel visual de termos, entidades e glossário deste livro")
        self.btn_manage_glossary.clicked.connect(self._open_glossary_dialog)
        gloss_row.addWidget(self.btn_manage_glossary)
        cfg_grid.addLayout(gloss_row, 3, 1)

        cfg_grid.addWidget(QLabel("Intervalo:"), 4, 0, Qt.AlignmentFlag.AlignTop)
        range_col = QVBoxLayout()
        range_col.setSpacing(6)
        range_radios = FlowLayout(h_spacing=12, v_spacing=4)
        self.range_group = QButtonGroup(self)
        self.radio_entire_book = QRadioButton("Livro inteiro")
        self.radio_entire_book.setChecked(True)
        self.radio_range_book = QRadioButton("Do capítulo/pág:")
        self.range_group.addButton(self.radio_entire_book)
        self.range_group.addButton(self.radio_range_book)

        self.lbl_units_info = QLabel("")
        self.lbl_units_info.setStyleSheet("color: #64748b; font-size: 11px;")
        self.lbl_units_info.setWordWrap(True)

        range_radios.addWidget(self.radio_entire_book)
        range_radios.addWidget(self.radio_range_book)
        range_radios.addWidget(self.lbl_units_info)
        range_col.addLayout(range_radios)

        range_combos_row = QHBoxLayout()
        range_combos_row.setSpacing(8)
        self.combo_range_start = QComboBox()
        make_combo_responsive(self.combo_range_start, min_chars=6)
        self.combo_range_start.setEnabled(False)

        self.lbl_range_to = QLabel("até:")
        self.lbl_range_to.setEnabled(False)

        self.combo_range_end = QComboBox()
        make_combo_responsive(self.combo_range_end, min_chars=6)
        self.combo_range_end.setEnabled(False)

        self.radio_range_book.toggled.connect(self._on_range_toggled)

        range_combos_row.addWidget(self.combo_range_start, 1)
        range_combos_row.addWidget(self.lbl_range_to)
        range_combos_row.addWidget(self.combo_range_end, 1)
        range_col.addLayout(range_combos_row)
        cfg_grid.addLayout(range_col, 4, 1)

        cfg_grid.addWidget(QLabel("Pasta de saída:"), 5, 0)
        out_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit(DEFAULT_OUTPUT_DIR)
        self.output_dir_edit.editingFinished.connect(self._persist_output_dir)
        self.btn_pick_dir = QPushButton("Escolher...")
        self.btn_pick_dir.setToolTip("Escolher pasta de destino para salvar livros traduzidos")
        self.btn_pick_dir.clicked.connect(self._pick_output_dir)
        self.btn_open_dir = QPushButton("Abrir")
        self.btn_open_dir.setToolTip("Abrir pasta de saída no Explorer")
        self.btn_open_dir.clicked.connect(lambda: self._open_in_explorer(self.output_dir_edit.text().strip()))
        out_row.addWidget(self.output_dir_edit, 1)
        out_row.addWidget(self.btn_pick_dir)
        out_row.addWidget(self.btn_open_dir)
        cfg_grid.addLayout(out_row, 5, 1)

        self.advanced_panel.hide()
        cfg_root.addWidget(self.advanced_panel)

        root_layout.addWidget(cfg_group)

        # Progress Group
        prog_group = QGroupBox("3. Progresso, Velocidade e Logs")
        prog_layout = QVBoxLayout(prog_group)
        prog_layout.setSpacing(8)

        prog_top = QHBoxLayout()
        self.lbl_step = QLabel("Pronto para traduzir.")
        self.lbl_step.setStyleSheet("font-weight: 600; color: #f8fafc;")
        self.lbl_step.setWordWrap(True)
        self.lbl_metrics = QLabel("")
        self.lbl_metrics.setStyleSheet("color: #38bdf8; font-weight: 600;")
        prog_top.addWidget(self.lbl_step, 1)
        prog_top.addWidget(self.lbl_metrics)
        prog_layout.addLayout(prog_top)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        prog_layout.addWidget(self.progress_bar)

        self.lbl_saved_path = QLabel("")
        self.lbl_saved_path.setStyleSheet("color: #86efac; font-weight: 600;")
        self.lbl_saved_path.setWordWrap(True)
        self.lbl_saved_path.hide()
        prog_layout.addWidget(self.lbl_saved_path)

        self.logs_edit = QPlainTextEdit()
        self.logs_edit.setReadOnly(True)
        self.logs_edit.setMinimumHeight(140)
        self.logs_edit.setStyleSheet(
            "background-color: #080d1a; font-family: Consolas, monospace; font-size: 12px;"
        )
        prog_layout.addWidget(self.logs_edit)

        prog_btns = FlowLayout(h_spacing=8, v_spacing=8)
        self.btn_cancel = QPushButton("Cancelar / Pausar (Salva Cache)")
        self.btn_cancel.setObjectName("btnDanger")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_translation)

        self.btn_open_book = QPushButton("Abrir Livro")
        self.btn_open_book.setObjectName("btnInfo")
        self.btn_open_book.hide()
        self.btn_open_book.clicked.connect(self._open_translated_book)

        self.btn_show_file = QPushButton("Mostrar na Pasta")
        self.btn_show_file.setObjectName("btnSuccess")
        self.btn_show_file.hide()
        self.btn_show_file.clicked.connect(lambda: self._open_in_explorer(self.last_output_path or ""))

        self.btn_send_calibre = QPushButton("Enviar p/ Calibre")
        self.btn_send_calibre.setObjectName("btnCalibre")
        self.btn_send_calibre.hide()
        self.btn_send_calibre.clicked.connect(self._send_to_calibre)

        self.btn_save_as = QPushButton("Salvar Cópia Como...")
        self.btn_save_as.hide()
        self.btn_save_as.clicked.connect(self._save_copy_as)

        self.btn_export_partial = QPushButton("Gerar Arquivo Parcial Agora")
        self.btn_export_partial.setObjectName("btnInfo")
        self.btn_export_partial.setToolTip("Exportar os capítulos já traduzidos sem interromper o processo")
        self.btn_export_partial.hide()
        self.btn_export_partial.clicked.connect(self._export_partial_now)

        self.btn_retranslate_qa = QPushButton("Inspecionar / Retraduzir QA")
        self.btn_retranslate_qa.setObjectName("btnWarning")
        self.btn_retranslate_qa.hide()
        self.btn_retranslate_qa.clicked.connect(self._open_qa_dialog)

        prog_btns.addWidget(self.btn_cancel)
        prog_btns.addWidget(self.btn_export_partial)
        prog_btns.addWidget(self.btn_open_book)
        prog_btns.addWidget(self.btn_show_file)
        prog_btns.addWidget(self.btn_send_calibre)
        prog_btns.addWidget(self.btn_save_as)
        prog_btns.addWidget(self.btn_retranslate_qa)
        prog_layout.addLayout(prog_btns)

        root_layout.addWidget(prog_group)

        scroll.setWidget(container)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("mainTabs")
        self.tabs.addTab(scroll, "Traduzir Livro")

        reader_widget = self._build_reader_tab()
        self.tabs.addTab(reader_widget, "Ler Agora (Leitor ao Vivo)")
        self.tabs.currentChanged.connect(self._on_tab_changed)

        self.setCentralWidget(self.tabs)

    def _build_reader_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        self.lbl_reader_book = QLabel("<b>Nenhum livro selecionado</b>")
        self.lbl_reader_book.setStyleSheet("font-size: 13px; color: #38bdf8;")
        self.lbl_reader_book.setWordWrap(True)
        layout.addWidget(self.lbl_reader_book)

        top_bar = FlowLayout(h_spacing=8, v_spacing=6)
        top_bar.addWidget(QLabel("Modo:"))
        self.reader_mode_combo = QComboBox()
        make_combo_responsive(self.reader_mode_combo, min_chars=18)
        self.reader_mode_combo.addItem("Modo Leitura (Texto Fluido)", "reading")
        self.reader_mode_combo.addItem("Modo Comparação (Lado a Lado)", "compare")
        self.reader_mode_combo.currentIndexChanged.connect(self._on_reader_mode_changed)
        top_bar.addWidget(self.reader_mode_combo)

        self.btn_refresh_reader = QPushButton("Atualizar Leitor")
        self.btn_refresh_reader.setProperty("readerTool", True)
        self.btn_refresh_reader.clicked.connect(self._refresh_reader)
        top_bar.addWidget(self.btn_refresh_reader)

        self.btn_correct_glossary = QPushButton("Corrigir no Glossário...")
        self.btn_correct_glossary.setProperty("readerTool", True)
        self.btn_correct_glossary.clicked.connect(self._open_glossary_dialog)
        top_bar.addWidget(self.btn_correct_glossary)

        self.btn_reader_font_dec = QPushButton("A-")
        self.btn_reader_font_dec.setProperty("readerTool", True)
        self.btn_reader_font_dec.setToolTip("Diminuir tamanho da fonte no leitor")
        self.btn_reader_font_dec.clicked.connect(lambda: self._adjust_reader_font(-2))
        top_bar.addWidget(self.btn_reader_font_dec)

        self.btn_reader_font_inc = QPushButton("A+")
        self.btn_reader_font_inc.setProperty("readerTool", True)
        self.btn_reader_font_inc.setToolTip("Aumentar tamanho da fonte no leitor")
        self.btn_reader_font_inc.clicked.connect(lambda: self._adjust_reader_font(2))
        top_bar.addWidget(self.btn_reader_font_inc)

        self.btn_reader_prev = QPushButton("← Cap. Anterior")
        self.btn_reader_prev.setProperty("readerTool", True)
        self.btn_reader_prev.setEnabled(False)
        self.btn_reader_prev.clicked.connect(lambda: self._reader_step_chapter(-1))
        top_bar.addWidget(self.btn_reader_prev)

        self.btn_reader_next = QPushButton("Próximo Cap. →")
        self.btn_reader_next.setProperty("readerTool", True)
        self.btn_reader_next.setEnabled(False)
        self.btn_reader_next.clicked.connect(lambda: self._reader_step_chapter(1))
        top_bar.addWidget(self.btn_reader_next)

        layout.addLayout(top_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_box = QGroupBox("Capítulos do Livro")
        left_layout = QVBoxLayout(left_box)
        left_layout.setContentsMargins(6, 8, 6, 8)
        self.reader_chapter_list = QListWidget()
        self.reader_chapter_list.currentRowChanged.connect(self._on_reader_chapter_selected)
        left_layout.addWidget(self.reader_chapter_list)
        splitter.addWidget(left_box)

        right_box = QGroupBox("Conteúdo do Capítulo")
        right_layout = QVBoxLayout(right_box)
        right_layout.setContentsMargins(6, 8, 6, 8)

        self.reader_stack = QStackedWidget()

        self.reader_browser = QTextBrowser()
        self.reader_browser.setOpenExternalLinks(True)
        self.reader_browser.setStyleSheet(
            "font-size: 15px; line-height: 1.6; padding: 16px; background-color: #0f172a; color: #e2e8f0; border: none;"
        )
        self.reader_stack.addWidget(self.reader_browser)

        self.reader_table = QTableWidget()
        self.reader_table.setColumnCount(3)
        self.reader_table.setHorizontalHeaderLabels([
            "Original (Inglês)",
            "Tradução (PT-BR) [Dê 2 cliques para editar]",
            "Status",
        ])
        self.reader_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.reader_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.reader_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.reader_table.cellChanged.connect(self._on_reader_cell_changed)
        self.reader_stack.addWidget(self.reader_table)

        right_layout.addWidget(self.reader_stack)
        splitter.addWidget(right_box)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        layout.addWidget(splitter, 1)

        return widget

    def _get_selected_file_hash(self) -> str:
        if self._selected_file_hash:
            return self._selected_file_hash
        if not self.selected_input_path or not os.path.exists(self.selected_input_path):
            return ""
        self._selected_file_hash = compute_file_hash(self.selected_input_path)
        return self._selected_file_hash

    def _on_reader_timer_tick(self) -> None:
        if (
            hasattr(self, "tabs")
            and self.tabs.currentIndex() == 1
            and self.trans_worker
            and self.trans_worker.isRunning()
        ):
            self._refresh_reader()

    def _on_tab_changed(self, idx: int) -> None:
        if idx == 1:
            self._refresh_reader()

    def _on_reader_mode_changed(self) -> None:
        mode = self.reader_mode_combo.currentData()
        if mode == "reading":
            self.reader_stack.setCurrentIndex(0)
        else:
            self.reader_stack.setCurrentIndex(1)
        self._display_chapter_content(self._current_reader_chapter)

    def _on_chapter_done(self, chapter_idx: int) -> None:
        if hasattr(self, "tabs") and self.tabs.currentIndex() == 1:
            self._refresh_reader()

    def _refresh_reader(self) -> None:
        if not self.selected_input_path or not os.path.exists(self.selected_input_path):
            self.lbl_reader_book.setText("<b>Nenhum livro selecionado</b>")
            self._reader_chapters = []
            self.reader_chapter_list.clear()
            self.reader_browser.clear()
            self.reader_table.setRowCount(0)
            return

        book_hash = self._get_selected_file_hash()
        latest_job = self.job_store.get_latest_job(book_hash)
        if not latest_job:
            base_name = os.path.basename(self.selected_input_path)
            self.lbl_reader_book.setText(f"<b>Livro:</b> {base_name} (inicie a tradução para gerar capítulos)")
            self._reader_chapters = []
            self.reader_chapter_list.clear()
            return

        job_id = latest_job["job_id"]
        self._current_reader_job_id = job_id
        base_name = os.path.basename(self.selected_input_path)
        self.lbl_reader_book.setText(
            f"<b>Livro:</b> {base_name} • Motor: {latest_job['engine']} ({latest_job['model']})"
        )

        chapters = self.job_store.get_chapters(job_id)
        self._reader_chapters = chapters
        cur_row = self.reader_chapter_list.currentRow()

        new_labels = []
        for ch in chapters:
            icon = section_icon(ch.get("section_type", ""), ch["status"])
            ch_title = (ch.get("title") or "").strip() or f"Cap {ch['chapter'] + 1}"
            new_labels.append(f"{icon} {ch_title} ({ch['done_segments']}/{ch['total_segments']})")
        existing_labels = [
            self.reader_chapter_list.item(i).text()
            for i in range(self.reader_chapter_list.count())
        ]
        if new_labels != existing_labels:
            self.reader_chapter_list.blockSignals(True)
            try:
                self.reader_chapter_list.clear()
                for txt in new_labels:
                    self.reader_chapter_list.addItem(txt)
                if chapters:
                    target_row = cur_row if (0 <= cur_row < len(chapters)) else 0
                    self.reader_chapter_list.setCurrentRow(target_row)
            finally:
                self.reader_chapter_list.blockSignals(False)
            if chapters:
                target_row = cur_row if (0 <= cur_row < len(chapters)) else 0
                self._display_chapter_content(chapters[target_row]["chapter"])
        self._update_reader_nav_buttons()

    def _on_reader_chapter_selected(self, row: int) -> None:
        self._update_reader_nav_buttons()
        if 0 <= row < len(self._reader_chapters):
            chapter_idx = self._reader_chapters[row]["chapter"]
            self._display_chapter_content(chapter_idx)

    def _adjust_reader_font(self, delta: int) -> None:
        self._reader_font_size = max(11, min(28, self._reader_font_size + delta))
        self.reader_browser.setStyleSheet(
            f"font-size: {self._reader_font_size}px; line-height: 1.65; padding: 16px; "
            "background-color: #0f172a; color: #e2e8f0; border: none;"
        )
        if self._current_reader_job_id is not None and self._reader_chapters:
            self._display_chapter_content(self._current_reader_chapter)

    def _reader_step_chapter(self, step: int) -> None:
        count = self.reader_chapter_list.count()
        if count <= 0:
            return
        cur = self.reader_chapter_list.currentRow()
        if cur < 0:
            target = 0
        else:
            target = max(0, min(count - 1, cur + step))
        if target != cur:
            self.reader_chapter_list.setCurrentRow(target)

    def _update_reader_nav_buttons(self) -> None:
        if not hasattr(self, "btn_reader_prev"):
            return
        count = self.reader_chapter_list.count()
        cur = self.reader_chapter_list.currentRow()
        self.btn_reader_prev.setEnabled(count > 1 and cur > 0)
        self.btn_reader_next.setEnabled(count > 1 and 0 <= cur < count - 1)

    def _display_chapter_content(self, chapter_idx: int) -> None:
        if not self._current_reader_job_id:
            return
        self._current_reader_chapter = chapter_idx
        segments = self.job_store.get_segments(self._current_reader_job_id, chapter_idx)
        self._current_reader_segments = segments
        if not segments:
            self.reader_browser.setHtml("<p style='color: #94a3b8;'>Nenhum segmento encontrado neste capítulo.</p>")
            self.reader_table.setRowCount(0)
            return

        keys = [s["cache_key"] for s in segments]
        cached_translations = self.cache.get_many(keys)
        manual_keys = self.cache.get_manual_keys(keys)

        mode = self.reader_mode_combo.currentData()
        if mode == "reading":
            html_parts = []
            for s in segments:
                tr = cached_translations.get(s["cache_key"])
                text_html = format_reader_html(tr if tr else s["source_text"], is_untranslated=not bool(tr))
                html_parts.append(
                    f"<p style='margin-bottom: 16px; font-size: {self._reader_font_size}px;'>{text_html}</p>"
                )
            self.reader_browser.setHtml("".join(html_parts))
        else:
            self._loading_reader = True
            self.reader_table.setUpdatesEnabled(False)
            try:
                self.reader_table.setRowCount(len(segments))
                for r, s in enumerate(segments):
                    src_item = QTableWidgetItem(s["source_text"])
                    src_item.setFlags(src_item.flags() & ~Qt.ItemFlag.ItemIsEditable)

                    tr_text = cached_translations.get(s["cache_key"]) or ""
                    dst_item = QTableWidgetItem(tr_text)
                    dst_item.setFlags(dst_item.flags() | Qt.ItemFlag.ItemIsEditable)

                    is_man = s["cache_key"] in manual_keys
                    st_str = "Manual ✍️" if is_man else ("Traduzido" if tr_text else "Pendente")
                    st_item = QTableWidgetItem(st_str)
                    st_item.setFlags(st_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    if is_man:
                        st_item.setForeground(QColor("#38bdf8"))
                    elif tr_text:
                        st_item.setForeground(QColor("#4ade80"))
                    else:
                        st_item.setForeground(QColor("#94a3b8"))

                    self.reader_table.setItem(r, 0, src_item)
                    self.reader_table.setItem(r, 1, dst_item)
                    self.reader_table.setItem(r, 2, st_item)
            finally:
                self.reader_table.setUpdatesEnabled(True)
                self._loading_reader = False

    def _on_reader_cell_changed(self, row: int, col: int) -> None:
        if self._loading_reader or col != 1:
            return
        if not (0 <= row < len(self._current_reader_segments)):
            return
        seg = self._current_reader_segments[row]
        item = self.reader_table.item(row, col)
        if not item:
            return
        new_text = item.text()
        cache_key = seg["cache_key"]
        src = seg["source_text"]
        self.cache.set(cache_key, src, new_text, manual=1)

        st_item = self.reader_table.item(row, 2)
        if st_item:
            st_item.setText("Manual ✍️")
            st_item.setForeground(QColor("#38bdf8"))
        self._on_log_queued(f"[Leitor] Segmento {row + 1} editado e protegido com manual=1.")

    def _on_log_queued(self, msg: str) -> None:
        self._log_queue.append(msg)

    def _on_progress_queued(self, current: int, total: int, message: str) -> None:
        self._progress_queue.append((current, total, message))

    def _drain_ui_queues(self) -> None:
        if self._log_queue:
            batch = []
            while self._log_queue:
                batch.append(self._log_queue.popleft())
            self.logs_edit.appendPlainText("\n".join(batch))
            self.logs_edit.document().setMaximumBlockCount(5000)

        if self._progress_queue:
            current, total, message = self._progress_queue[-1]
            self._progress_queue.clear()
            self._on_progress_changed(current, total, message)

    def _export_partial_now(self) -> None:
        if not self.selected_input_path or not os.path.exists(self.selected_input_path):
            QMessageBox.warning(self, "Aviso", "Nenhum livro selecionado.")
            return
        if self._partial_worker and self._partial_worker.isRunning():
            return

        out_dir = self._persist_output_dir()
        base = os.path.basename(self.selected_input_path)
        stem, ext = os.path.splitext(base)
        stem = sanitize_output_stem(stem)
        ext = ext.lower()
        mobi_fmt = self.mobi_combo.currentData()
        out_ext = ext if ext not in (".mobi", ".azw3") else f".{mobi_fmt}"
        partial_output = os.path.join(out_dir, f"{stem}_parcial{out_ext}")

        try:
            engine = self.engine_combo.currentData()
            provider_profile = self._effective_provider_profile(engine)
            ol_url = self._get_local_url("ollama_local", OllamaTranslator.DEFAULT_URL)
            lm_url = self._get_local_url("lmstudio_local", LMStudioTranslator.DEFAULT_URL)
            model_name = self.model_combo.currentText().strip()

            base_translator = build_translator(
                engine=engine,
                source_lang=self.source_combo.currentData(),
                target_lang=self.target_combo.currentData(),
                ollama_url=ol_url,
                ollama_model=model_name or "qwen2.5:7b",
                lmstudio_url=lm_url,
                lmstudio_model=model_name or "local-model",
                glossary=getattr(self, "_active_glossary", ""),
                cache=self.cache,
                provider_profile=provider_profile,
                editorial_ptbr=self.editorial_chk.isChecked(),
                use_context=self.context_chk.isChecked(),
            )
        except Exception as exc:
            self._on_log_queued(f"[Parcial] Erro ao preparar exportação: {exc}")
            QMessageBox.critical(self, "Erro na Exportação Parcial", str(exc))
            return

        self.btn_export_partial.setEnabled(False)
        self.btn_export_partial.setText("Exportando Parcial...")
        self._on_log_queued(f"[Parcial] Exportando arquivo parcial em segundo plano: {base}...")

        self._partial_worker = PartialExportWorker(
            input_path=self.selected_input_path,
            output_path=partial_output,
            base_translator=base_translator,
            cache=self.cache,
            bilingual=self.bilingual_check.isChecked(),
            mobi_output_format=mobi_fmt,
            chapter_range=self._selected_chapter_range(),
            skip_non_narrative=self.chk_skip_non_narrative.isChecked(),
            strip_watermarks=self.strip_watermarks_chk.isChecked(),
        )

        def _on_ok(res_path: str) -> None:
            self.btn_export_partial.setEnabled(True)
            self.btn_export_partial.setText("Gerar Arquivo Parcial Agora")
            self._on_log_queued(f"[Parcial] Arquivo parcial gerado com sucesso: {res_path}")
            QMessageBox.information(
                self,
                "Arquivo Parcial Gerado",
                f"O arquivo parcial com todo o conteúdo traduzido até o momento foi salvo em:\n\n{res_path}\n\nA tradução principal continuou em andamento sem qualquer pausa!",
            )

        def _on_err(err: str) -> None:
            self.btn_export_partial.setEnabled(True)
            self.btn_export_partial.setText("Gerar Arquivo Parcial Agora")
            self._on_log_queued(f"[Parcial] Erro ao exportar arquivo parcial: {err}")
            QMessageBox.critical(self, "Erro na Exportação Parcial", err)

        self._partial_worker.export_ok.connect(_on_ok)
        self._partial_worker.export_failed.connect(_on_err)
        self._partial_worker.start()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        self.drop_zone.dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.drop_zone.dropEvent(event)

    def _on_toggle_ollama_pull(self, checked: bool) -> None:
        self.ollama_pull_panel.setVisible(checked)
        self.btn_toggle_ollama_pull.setText(
            "⬇ Baixar no Ollama ▾" if checked else "⬇ Baixar no Ollama ▸"
        )

    def _on_toggle_advanced(self, checked: bool) -> None:
        self.advanced_panel.setVisible(checked)
        self.btn_toggle_advanced.setText(
            "⚙ Personalizar Opções Avançadas ▾"
            if checked
            else "⚙ Personalizar Opções Avançadas ▸"
        )

    def _on_option_toggled(self, key: str, value: bool) -> None:
        if not self._initializing:
            save_settings({key: value})
        self._update_preset_summary()

    def _on_lang_changed(self) -> None:
        if not self._initializing:
            save_settings({
                "source_lang": self.source_combo.currentData(),
                "target_lang": self.target_combo.currentData(),
            })
        self._update_preset_summary()

    def _apply_preset(self, preset_name: str) -> None:
        engine_map = {
            "cloud": "openai_compat",
            "google": "google",
            "local": "local_llm",
            "hybrid": "hybrid",
        }
        target_engine = engine_map.get(preset_name, "google")
        idx = self.engine_combo.findData(target_engine)
        if idx >= 0:
            self.engine_combo.setCurrentIndex(idx)

        self.editorial_chk.setChecked(True)
        self.auto_glossary_chk.setChecked(True)
        self.chk_skip_non_narrative.setChecked(True)
        self.strip_watermarks_chk.setChecked(True)

        if preset_name in ("cloud", "local", "hybrid"):
            self.auto_qa_chk.setChecked(True)
            self.context_chk.setChecked(True)

        if not self._initializing:
            prof = self.provider_combo.currentData()
            save_settings({
                "engine": target_engine,
                "provider_id": prof.id if isinstance(prof, ProviderProfile) else "",
                "editorial_ptbr": self.editorial_chk.isChecked(),
                "auto_glossary": self.auto_glossary_chk.isChecked(),
                "skip_non_narrative": self.chk_skip_non_narrative.isChecked(),
                "strip_watermarks": self.strip_watermarks_chk.isChecked(),
                "auto_qa_fix": self.auto_qa_chk.isChecked(),
                "use_context": self.context_chk.isChecked(),
            })
        self._sync_preset_buttons()
        self._update_preset_summary()

    def _sync_preset_buttons(self) -> None:
        if not hasattr(self, "preset_group"):
            return
        eng = self.engine_combo.currentData()
        mapping = {
            "openai_compat": self.btn_preset_cloud,
            "google": self.btn_preset_google,
            "local_llm": self.btn_preset_local,
            "hybrid": self.btn_preset_hybrid,
        }
        target_btn = mapping.get(eng)
        if target_btn is not None:
            target_btn.blockSignals(True)
            try:
                target_btn.setChecked(True)
            finally:
                target_btn.blockSignals(False)

    def _update_preset_summary(self) -> None:
        if not hasattr(self, "lbl_preset_summary"):
            return
        eng = self.engine_combo.currentData()
        prof = self.provider_combo.currentData()
        if eng == "google":
            engine_label = "Google 4x Paralelo"
        elif eng == "openai_compat":
            engine_label = prof.name if isinstance(prof, ProviderProfile) else "IA em Nuvem"
        elif eng == "local_llm":
            model_txt = self.model_combo.currentText().strip()
            prof_name = prof.name if isinstance(prof, ProviderProfile) else "IA Local"
            engine_label = f"{prof_name} ({model_txt})" if model_txt else prof_name
        elif eng == "hybrid":
            prof_name = prof.name if isinstance(prof, ProviderProfile) else "IA"
            engine_label = f"Híbrido (Google + {prof_name})"
        else:
            engine_label = str(eng or "Google")

        badges: list[str] = [engine_label]
        if self.editorial_chk.isChecked():
            badges.append("Editorial PT-BR")
        if self.auto_glossary_chk.isChecked():
            badges.append("Glossário Auto")
        if self.strip_watermarks_chk.isChecked():
            badges.append("Sem Watermarks")
        if self.auto_qa_chk.isChecked():
            badges.append("Auto-QA")
        if eng in ("openai_compat", "local_llm", "hybrid") and self.context_chk.isChecked():
            badges.append("Contexto")
        if self.bilingual_check.isChecked():
            badges.append("Bilíngue")

        self.lbl_preset_summary.setText("Melhor versão ativa: " + " • ".join(badges))

    def _load_saved_settings(self) -> None:
        cfg = load_settings()
        self._saved_provider_id: str = str(cfg.get("provider_id") or "")
        self.output_dir_edit.setText(cfg.get("output_dir") or DEFAULT_OUTPUT_DIR)
        self.editorial_chk.setChecked(bool(cfg.get("editorial_ptbr", True)))
        self.context_chk.setChecked(bool(cfg.get("use_context", True)))
        self.chk_skip_non_narrative.setChecked(bool(cfg.get("skip_non_narrative", True)))
        self.auto_glossary_chk.setChecked(bool(cfg.get("auto_glossary", True)))
        self.strip_watermarks_chk.setChecked(bool(cfg.get("strip_watermarks", True)))
        self.auto_qa_chk.setChecked(bool(cfg.get("auto_qa_fix", True)))

        saved_src = cfg.get("source_lang")
        if saved_src:
            idx = self.source_combo.findData(saved_src)
            if idx >= 0:
                self.source_combo.setCurrentIndex(idx)

        saved_tgt = cfg.get("target_lang")
        if saved_tgt:
            idx = self.target_combo.findData(saved_tgt)
            if idx >= 0:
                self.target_combo.setCurrentIndex(idx)

        saved_eng = cfg.get("engine")
        if saved_eng:
            idx = self.engine_combo.findData(saved_eng)
            if idx >= 0:
                self.engine_combo.setCurrentIndex(idx)

    def _restore_saved_provider(self) -> None:
        saved_pid = getattr(self, "_saved_provider_id", "")
        if not saved_pid:
            return
        for idx in range(self.provider_combo.count()):
            p = self.provider_combo.itemData(idx)
            if isinstance(p, ProviderProfile) and p.id == saved_pid:
                self.provider_combo.setCurrentIndex(idx)
                break

    def _persist_output_dir(self) -> str:
        raw = self.output_dir_edit.text().strip() or DEFAULT_OUTPUT_DIR
        abs_path = os.path.abspath(os.path.expanduser(raw))
        os.makedirs(abs_path, exist_ok=True)
        self.output_dir_edit.setText(abs_path)
        save_settings({"output_dir": abs_path})
        return abs_path

    def _pick_output_dir(self) -> None:
        current = self.output_dir_edit.text().strip() or DEFAULT_OUTPUT_DIR
        os.makedirs(current, exist_ok=True)
        chosen = QFileDialog.getExistingDirectory(
            self, "Escolha a pasta para salvar os livros traduzidos", current
        )
        if chosen:
            abs_path = os.path.abspath(chosen)
            self.output_dir_edit.setText(abs_path)
            save_settings({"output_dir": abs_path})

    def _open_in_explorer(self, target: str) -> None:
        if not target:
            target = self._persist_output_dir()
        if os.path.isfile(target):
            subprocess.Popen(f'explorer.exe /select,"{os.path.abspath(target)}"')
        else:
            os.makedirs(target, exist_ok=True)
            subprocess.Popen(["explorer.exe", os.path.abspath(target)])

    def _browse_input_file(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Selecionar livro para traduzir",
            "",
            "Livros (*.epub *.pdf *.mobi *.azw3);;Todos os arquivos (*.*)",
        )
        if chosen:
            self._set_input_file(chosen)

    def _on_range_toggled(self, checked: bool) -> None:
        self.combo_range_start.setEnabled(checked)
        self.lbl_range_to.setEnabled(checked)
        self.combo_range_end.setEnabled(checked)

    def _on_skip_non_narrative_toggled(self, checked: bool) -> None:
        if not self._initializing:
            save_settings({"skip_non_narrative": checked})
        self._populate_range_combos()
        self._update_preset_summary()

    def _selected_chapter_range(self) -> Optional[tuple[int, int]]:
        if not self.radio_range_book.isChecked() or self.combo_range_start.count() == 0:
            return None
        st_val = self.combo_range_start.currentData()
        en_val = self.combo_range_end.currentData()
        if st_val is None or en_val is None:
            return None
        s_i, e_i = int(st_val), int(en_val)
        return (min(s_i, e_i), max(s_i, e_i))

    def _populate_range_combos(self) -> None:
        self.combo_range_start.clear()
        self.combo_range_end.clear()
        units = self._book_units
        if not units:
            return
        skip_nn = self.chk_skip_non_narrative.isChecked()
        filtered = [u for u in units if u.get("is_narrative", True)] if skip_nn else units
        display_units = filtered if filtered else units
        for u in display_units:
            icon = u.get("icon") or ""
            label = u.get("display_label") or u.get("title") or f"Unidade {u['index'] + 1}"
            text = f"{icon} {label}".strip() if icon and icon not in ("⚪", "🟢") else label
            one_based = u["index"] + 1
            self.combo_range_start.addItem(text, one_based)
            self.combo_range_end.addItem(text, one_based)
        if display_units:
            self.combo_range_start.setCurrentIndex(0)
            self.combo_range_end.setCurrentIndex(len(display_units) - 1)

    def _set_input_file(self, path: str) -> None:
        if not os.path.exists(path):
            return
        self.selected_input_path = os.path.abspath(path)
        self._selected_file_hash = None
        try:
            self._selected_file_hash = compute_file_hash(self.selected_input_path)
        except Exception:
            pass
        mb = os.path.getsize(self.selected_input_path) / (1024 * 1024)
        self.lbl_selected_file.setText(
            f"Selecionado: {os.path.basename(self.selected_input_path)} ({mb:.2f} MB)"
        )
        is_mobi_file = os.path.splitext(self.selected_input_path)[1].lower() in (".mobi", ".azw3")
        self.lbl_mobi.setVisible(is_mobi_file)
        self.mobi_combo.setVisible(is_mobi_file)
        self.btn_open_book.hide()
        self.btn_send_calibre.hide()
        warn, reason = is_likely_already_translated(self.selected_input_path)
        if warn:
            self.lbl_file_warning.setText(
                f"Aviso: {reason} Traduzir este arquivo novamente pode gerar texto retraduzido ou redundante."
            )
            self.file_warning_banner.show()
        else:
            self.lbl_file_warning.clear()
            self.file_warning_banner.hide()
        self._book_units = []
        try:
            units = list_book_units(self.selected_input_path)
            if units:
                self._book_units = units
                self._populate_range_combos()
                narrative_cnt = sum(1 for u in units if u.get("is_narrative", True))
                non_narrative_cnt = len(units) - narrative_cnt
                if non_narrative_cnt > 0:
                    self.lbl_units_info.setText(
                        f"({len(units)} seções: {narrative_cnt} narrativos, {non_narrative_cnt} pré/pós-textuais)"
                    )
                else:
                    self.lbl_units_info.setText(f"(Total detectado: {len(units)} unidades)")
            else:
                self._populate_range_combos()
                self.lbl_units_info.setText("(Contagem disponível após iniciar)")
        except Exception:
            self.lbl_units_info.setText("")
        if hasattr(self, "tabs") and self.tabs.currentIndex() == 1:
            self._refresh_reader()

    def _get_local_url(self, profile_id: str, default_url: str) -> str:
        prof = get_profile_by_id(profile_id)
        if prof and prof.base_url:
            url = prof.base_url.strip().rstrip("/")
            if is_ollama_profile(prof) and url.endswith("/v1"):
                url = url[:-3]
            return url
        return default_url

    def refresh_status(self) -> None:
        if self.status_worker and self.status_worker.isRunning():
            return
        self.btn_refresh.setEnabled(False)
        self.status_worker = StatusWorker(
            self._get_local_url("ollama_local", OllamaTranslator.DEFAULT_URL),
            self._get_local_url("lmstudio_local", LMStudioTranslator.DEFAULT_URL),
            self.cache,
        )
        self.status_worker.status_ready.connect(self._on_status_ready)
        self.status_worker.start()

    def _on_status_ready(self, data: dict) -> None:
        self.btn_refresh.setEnabled(True)
        ol = data["ollama"]
        lm = data["lmstudio"]
        self.ollama_models = ol.get("models", [])
        self.lmstudio_models = lm.get("models", [])

        servers = data.get("servers", [])
        if servers:
            parts = []
            for s in servers:
                cnt = len(s.get("models") or [])
                parts.append(f"{s['name']} ({cnt})" if cnt else s["name"])
            self.lbl_local_ai_badge.setText("● IA Local: " + " • ".join(parts))
            self.lbl_local_ai_badge.setStyleSheet(
                "background:#162032; border:1px solid #22c55e; border-radius:12px; padding:4px 10px; color:#86efac;"
            )
        else:
            self.lbl_local_ai_badge.setText("● IA Local: Offline")
            self.lbl_local_ai_badge.setStyleSheet(
                "background:#162032; border:1px solid #64748b; border-radius:12px; padding:4px 10px; color:#94a3b8;"
            )

        if data["calibre_found"]:
            self.lbl_calibre_badge.setText("● Calibre OK (MOBI/AZW3)")
            self.lbl_calibre_badge.setStyleSheet(
                "background:#162032; border:1px solid #22c55e; border-radius:12px; padding:4px 10px; color:#86efac;"
            )
        else:
            self.lbl_calibre_badge.setText("● Calibre ausente (MOBI→EPUB)")
            self.lbl_calibre_badge.setStyleSheet(
                "background:#162032; border:1px solid #f59e0b; border-radius:12px; padding:4px 10px; color:#fde68a;"
            )

        self.lbl_cache_badge.setText(f"Cache: {data['cache_segments']} segmentos")
        if self.engine_combo.currentData() == "local_llm":
            self._populate_model_combo()

    def _populate_model_combo(self) -> None:
        prof = self.provider_combo.currentData()
        prev = self.model_combo.currentText().strip()
        self.model_combo.clear()
        if isinstance(prof, ProviderProfile):
            if is_ollama_profile(prof):
                models = self.ollama_models or ([prof.model] if prof.model else ["qwen2.5:7b", "gemma3:4b"])
            elif prof.id == "lmstudio_local":
                models = self.lmstudio_models or ([prof.model] if prof.model else ["local-model"])
            else:
                models = get_profile_models(prof) or ([prof.model] if prof.model else ["default"])
            if prof.model and prof.model not in models:
                models = [prof.model, *models]
            self.model_combo.addItems(models)
            if prev and self.model_combo.findText(prev) >= 0:
                self.model_combo.setCurrentText(prev)
            elif prof.model:
                self.model_combo.setCurrentText(prof.model)

    def _open_provider_dialog(self) -> None:
        dlg = ProviderConfigDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._refresh_provider_combo()

    def _refresh_provider_combo(self) -> None:
        eng = self.engine_combo.currentData()
        prev_id = self.provider_combo.currentData().id if self.provider_combo.currentData() else None
        self.provider_combo.blockSignals(True)
        try:
            self.provider_combo.clear()
            profiles = load_profiles()
            if eng == "local_llm":
                filtered = [p for p in profiles if is_local_profile(p)] or profiles
            elif eng == "openai_compat":
                filtered = [p for p in profiles if not is_local_profile(p)] or profiles
            else:
                filtered = profiles
            for p in filtered:
                self.provider_combo.addItem(f"{p.name} ({p.model})", p)
            if prev_id:
                for idx in range(self.provider_combo.count()):
                    p = self.provider_combo.itemData(idx)
                    if p and p.id == prev_id:
                        self.provider_combo.setCurrentIndex(idx)
                        break
        finally:
            self.provider_combo.blockSignals(False)
        if eng == "local_llm":
            self._populate_model_combo()

    def _on_provider_changed(self) -> None:
        if self.engine_combo.currentData() == "local_llm":
            self._populate_model_combo()
        if not self._initializing:
            prof = self.provider_combo.currentData()
            if isinstance(prof, ProviderProfile):
                save_settings({"provider_id": prof.id})
        self._update_preset_summary()

    def _on_engine_changed(self) -> None:
        eng = self.engine_combo.currentData()
        is_profile_engine = eng in ("openai_compat", "local_llm", "hybrid")
        is_local = eng == "local_llm"

        self.lbl_provider.setVisible(is_profile_engine)
        self.provider_widget.setVisible(is_profile_engine)
        self.lbl_model.setVisible(is_local)
        self.local_model_widget.setVisible(is_local)

        if eng == "hybrid":
            self.lbl_provider.setText("Revisor IA:")
        elif eng == "local_llm":
            self.lbl_provider.setText("Servidor Local:")
        else:
            self.lbl_provider.setText("Perfil:")

        self.lbl_glossary.setVisible(True)
        self.glossary_edit.setVisible(True)
        if hasattr(self, "btn_manage_glossary"):
            self.btn_manage_glossary.setVisible(True)

        if is_profile_engine:
            self._refresh_provider_combo()

        if not self._initializing:
            prof = self.provider_combo.currentData()
            save_settings({
                "engine": eng,
                "provider_id": prof.id if isinstance(prof, ProviderProfile) else "",
            })
        self._sync_preset_buttons()
        self._update_preset_summary()

    def _effective_provider_profile(self, engine: str) -> Optional[ProviderProfile]:
        if engine not in ("openai_compat", "local_llm", "hybrid"):
            return None
        prof = self.provider_combo.currentData()
        if not isinstance(prof, ProviderProfile):
            return None
        if engine == "local_llm":
            chosen_model = self.model_combo.currentText().strip()
            if chosen_model and chosen_model != prof.model:
                return replace(prof, model=chosen_model)
        return prof

    def _get_preferred_ai_profile(self) -> Optional[ProviderProfile]:
        prof = self._effective_provider_profile(self.engine_combo.currentData())
        if prof is not None:
            return prof
        profiles = load_profiles()
        if not profiles:
            return None
        return next((p for p in profiles if not is_local_profile(p)), profiles[0])

    def _clear_cache(self) -> None:
        reply = QMessageBox.question(
            self,
            "Limpar Cache",
            "Deseja remover todos os segmentos traduzidos salvos no cache SQLite?",
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.cache.clear()
            self.refresh_status()

    def _pull_ollama_model(self) -> None:
        if self.pull_worker and self.pull_worker.isRunning():
            return
        model_name = self.pull_combo.currentData()
        base_url = self._get_local_url("ollama_local", OllamaTranslator.DEFAULT_URL)
        self.btn_pull.setEnabled(False)
        self.lbl_pull_status.setText(f"Iniciando download de {model_name}...")
        self.pull_worker = OllamaPullWorker(base_url, model_name)
        self.pull_worker.progress_update.connect(
            lambda msg, pct: self.lbl_pull_status.setText(f"{msg} ({pct}%)")
        )
        self.pull_worker.pull_finished.connect(self._on_pull_finished)
        self.pull_worker.start()

    def _on_pull_finished(self, ok: bool, msg: str) -> None:
        self.btn_pull.setEnabled(True)
        self.lbl_pull_status.setText(msg)
        if ok:
            self.refresh_status()

    def _open_glossary_dialog(self) -> None:
        if not self.selected_input_path or not os.path.exists(self.selected_input_path):
            QMessageBox.warning(
                self, "Arquivo necessário", "Selecione ou arraste um arquivo (.epub, .pdf, .mobi ou .azw3) primeiro."
            )
            return
        try:
            book_hash = self._get_selected_file_hash()
            dlg = BookGlossaryDialog(
                self.selected_input_path,
                book_hash,
                self,
                active_profile=self._get_preferred_ai_profile(),
            )
            if dlg.exec() == QDialog.DialogCode.Accepted:
                g = load_book_glossary(book_hash)
                self._active_glossary = g
                self.lbl_units_info.setText(f"Glossário do livro atualizado ({len(g.entries)} termos).")
                if (
                    self.job_store.get_latest_job(book_hash)
                    and not (self.trans_worker and self.trans_worker.isRunning())
                ):
                    reply = QMessageBox.question(
                        self,
                        "Retraduzir trechos alterados?",
                        "Glossário salvo! Somente parágrafos que contenham termos alterados precisarão ser retraduzidos (os demais serão lidos do cache).\n\n"
                        f"Total de termos no glossário: {len(g.entries)}. Deseja aplicar agora?",
                    )
                    if reply == QMessageBox.StandardButton.Yes:
                        self._start_translation()
        except Exception as exc:
            self._on_log_queued(f"[Glossário] Erro ao abrir painel: {exc}")
            QMessageBox.critical(self, "Erro no Glossário", f"Não foi possível abrir os termos do livro:\n\n{exc}")

    def _start_preview(self) -> None:
        if not self.selected_input_path or not os.path.exists(self.selected_input_path):
            QMessageBox.warning(
                self, "Arquivo necessário", "Selecione ou arraste um arquivo (.epub, .pdf, .mobi ou .azw3) primeiro."
            )
            return

        try:
            snippet = extract_preview_snippet(self.selected_input_path, min_chars=200)
        except Exception as exc:
            self._on_log_queued(f"[Prévia] Erro na leitura: {exc}")
            QMessageBox.critical(self, "Erro na Leitura", f"Não foi possível extrair prévia do livro:\n\n{exc}")
            return

        if not snippet:
            QMessageBox.warning(
                self,
                "Aviso",
                "Nenhum parágrafo de texto encontrado para prévia rápida neste formato.",
            )
            return

        engine = self.engine_combo.currentData()
        provider_profile = self._effective_provider_profile(engine)
        model_name = self.model_combo.currentText().strip()
        ol_url = self._get_local_url("ollama_local", OllamaTranslator.DEFAULT_URL)
        lm_url = self._get_local_url("lmstudio_local", LMStudioTranslator.DEFAULT_URL)

        try:
            book_hash = self._get_selected_file_hash()
            active_glossary = load_book_glossary(book_hash)
            quick_notes = self.glossary_edit.toPlainText().strip()
            if quick_notes:
                quick_gloss = Glossary.from_text(quick_notes)
                active_glossary.merge(quick_gloss, overwrite=True)

            translator = build_translator(
                engine=engine,
                source_lang=self.source_combo.currentData(),
                target_lang=self.target_combo.currentData(),
                ollama_url=ol_url,
                ollama_model=model_name or "qwen2.5:7b",
                lmstudio_url=lm_url,
                lmstudio_model=model_name or "local-model",
                glossary=active_glossary,
                cache=self.cache,
                provider_profile=provider_profile,
                editorial_ptbr=self.editorial_chk.isChecked(),
                use_context=self.context_chk.isChecked(),
            )
        except Exception as exc:
            self._on_log_queued(f"[Prévia] Erro de configuração: {exc}")
            QMessageBox.critical(self, "Erro de Configuração", str(exc))
            return

        self.btn_preview.setEnabled(False)
        self.lbl_step.setText("Gerando prévia de 1 parágrafo...")

        self.preview_worker = PreviewWorker(translator, snippet)

        def _on_done(orig: str, trans: str, latency_ms: float, tps: Optional[float]) -> None:
            self.btn_preview.setEnabled(True)
            self.lbl_step.setText("Pronto para traduzir.")
            dlg = PreviewDialog(orig, trans, latency_ms, tps, self)
            dlg.exec()

        def _on_error(err: str) -> None:
            self.btn_preview.setEnabled(True)
            self.lbl_step.setText("Pronto para traduzir.")
            QMessageBox.critical(self, "Erro na Prévia", f"Falha ao gerar prévia: {err}")

        self.preview_worker.preview_done.connect(_on_done)
        self.preview_worker.preview_error.connect(_on_error)
        self.preview_worker.start()

    def _refresh_recent_books(self) -> None:
        if not hasattr(self, "recent_books_combo"):
            return
        self.recent_books_combo.clear()
        try:
            jobs = self.job_store.list_recent_jobs(limit=15)
        except Exception:
            jobs = []
        if not jobs:
            self.recent_books_combo.addItem("(Nenhum livro traduzido recentemente)", "")
            return
        seen_paths: set[str] = set()
        for job in jobs:
            in_path = job.get("input_path") or ""
            if not in_path or in_path in seen_paths:
                continue
            seen_paths.add(in_path)
            bname = os.path.basename(in_path)
            clean_name = sanitize_output_stem(os.path.splitext(bname)[0])
            if len(clean_name) > 52:
                clean_name = clean_name[:49].rstrip() + "..."
            done_c = int(job.get("done_chapters") or 0)
            tot_c = int(job.get("total_chapters") or 0)
            st = job.get("status") or ""
            exists_mark = "" if os.path.exists(in_path) else " [movido]"
            idx = self.recent_books_combo.count()
            self.recent_books_combo.addItem(f"{clean_name} ({done_c}/{tot_c} caps • {st}){exists_mark}", in_path)
            self.recent_books_combo.setItemData(idx, in_path, Qt.ItemDataRole.ToolTipRole)

    def _load_selected_recent(self, open_reader: bool = False) -> None:
        path = self.recent_books_combo.currentData()
        if not path:
            return
        if not os.path.exists(path):
            QMessageBox.warning(self, "Arquivo não encontrado", f"O arquivo não está mais em:\n{path}")
            return
        self._set_input_file(path)
        if open_reader and hasattr(self, "tabs"):
            self.tabs.setCurrentIndex(1)
            self._refresh_reader()

    def _on_multiple_files_dropped(self, files: list) -> None:
        added = 0
        for fpath in files:
            abs_p = os.path.abspath(fpath)
            if os.path.exists(abs_p) and abs_p not in self._batch_queue:
                self._batch_queue.append(abs_p)
                added += 1
        if self._batch_queue:
            self._set_input_file(self._batch_queue[0])
            self._refresh_queue_ui()
            if added:
                self._on_log_queued(f"[Fila] {added} livro(s) adicionado(s) à fila ({len(self._batch_queue)} no total).")

    def _add_files_to_queue(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Adicionar livros à fila de tradução",
            "",
            "Livros (*.epub *.pdf *.mobi *.azw3);;Todos os arquivos (*.*)",
        )
        if not files:
            return
        if self.selected_input_path and os.path.abspath(self.selected_input_path) not in self._batch_queue:
            self._batch_queue.append(os.path.abspath(self.selected_input_path))
        self._on_multiple_files_dropped(files)

    def _remove_selected_from_queue(self) -> None:
        row = self.queue_list.currentRow()
        if 0 <= row < len(self._batch_queue):
            del self._batch_queue[row]
            self._refresh_queue_ui()

    def _clear_queue(self) -> None:
        self._batch_queue.clear()
        self._batch_running = False
        self._batch_index = 0
        self._shared_queue_glossary = None
        self._refresh_queue_ui()

    def _refresh_queue_ui(self, statuses: Optional[dict[int, str]] = None) -> None:
        self.queue_list.clear()
        for idx, fpath in enumerate(self._batch_queue):
            st = (statuses or {}).get(idx, "⏳ Na fila")
            self.queue_list.addItem(f"{idx + 1}. {st} — {os.path.basename(fpath)}")
        self.lbl_queue_title.setText(f"<b>Fila de Livros ({len(self._batch_queue)}):</b>")
        if len(self._batch_queue) > 1:
            self.queue_container.show()
        else:
            self.queue_container.hide()

    def _set_queue_item_status(self, idx: int, status_label: str) -> None:
        if 0 <= idx < self.queue_list.count() and 0 <= idx < len(self._batch_queue):
            self.queue_list.item(idx).setText(
                f"{idx + 1}. {status_label} — {os.path.basename(self._batch_queue[idx])}"
            )

    def _start_estimate(self) -> None:
        if not self.selected_input_path or not os.path.exists(self.selected_input_path):
            QMessageBox.warning(
                self, "Arquivo necessário", "Selecione ou arraste um arquivo (.epub, .pdf, .mobi ou .azw3) primeiro."
            )
            return
        if self._estimate_worker and self._estimate_worker.isRunning():
            return

        engine = self.engine_combo.currentData()
        provider_profile = self._effective_provider_profile(engine)
        model_name = self.model_combo.currentText().strip()
        ol_url = self._get_local_url("ollama_local", OllamaTranslator.DEFAULT_URL)
        lm_url = self._get_local_url("lmstudio_local", LMStudioTranslator.DEFAULT_URL)

        try:
            book_hash = self._get_selected_file_hash()
            active_glossary = load_book_glossary(book_hash)
            quick_notes = self.glossary_edit.toPlainText().strip()
            if quick_notes:
                active_glossary.merge(Glossary.from_text(quick_notes), overwrite=True)

            translator = build_translator(
                engine=engine,
                source_lang=self.source_combo.currentData(),
                target_lang=self.target_combo.currentData(),
                ollama_url=ol_url,
                ollama_model=model_name or "qwen2.5:7b",
                lmstudio_url=lm_url,
                lmstudio_model=model_name or "local-model",
                glossary=active_glossary,
                cache=self.cache,
                provider_profile=provider_profile,
                editorial_ptbr=self.editorial_chk.isChecked(),
                use_context=self.context_chk.isChecked(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Erro de Configuração", str(exc))
            return

        self.btn_estimate.setEnabled(False)
        self.btn_estimate.setText("Estimando...")
        self._estimate_worker = EstimateWorker(
            input_path=self.selected_input_path,
            translator=translator,
            chapter_range=self._selected_chapter_range(),
            skip_non_narrative=self.chk_skip_non_narrative.isChecked(),
        )

        def _on_ready(stats: dict) -> None:
            self.btn_estimate.setEnabled(True)
            self.btn_estimate.setText("Estimar Tokens / Cache")
            msg = (
                f"Unidades incluídas: {stats['included_units']} / {stats['total_units']}\n"
                f"Total de blocos: {stats['total_segments']:,}\n"
                f"Já no cache (grátis/instantâneo): {stats['cached_segments']:,}\n"
                f"Blocos a traduzir: {stats['uncached_segments']:,} ({stats['uncached_unique']:,} únicos)\n"
                f"Caracteres pendentes: {stats['uncached_chars']:,}\n\n"
                f"Estimativa de tokens de entrada: ~{stats['est_input_tokens']:,}\n"
                f"Estimativa de tokens de saída: ~{stats['est_output_tokens']:,}\n"
                f"Requisições estimadas à API: ~{stats['est_requests']:,}"
            )
            self._on_log_queued(
                f"[Estimativa] {stats['uncached_unique']:,} blocos pendentes ({stats['cached_segments']:,} em cache), "
                f"~{stats['est_input_tokens'] + stats['est_output_tokens']:,} tokens totais, ~{stats['est_requests']:,} reqs."
            )
            QMessageBox.information(self, "Estimativa de Carga & Tokens", msg)

        def _on_err(err: str) -> None:
            self.btn_estimate.setEnabled(True)
            self.btn_estimate.setText("Estimar Tokens / Cache")
            QMessageBox.critical(self, "Erro na Estimativa", f"Não foi possível estimar carga:\n\n{err}")

        self._estimate_worker.estimate_ready.connect(_on_ready)
        self._estimate_worker.estimate_error.connect(_on_err)
        self._estimate_worker.start()

    def _start_next_queued_book(self) -> None:
        self._batch_index += 1
        if self._batch_index >= len(self._batch_queue):
            self._batch_running = False
            ok_cnt = sum(1 for _p, st in self._batch_results if st == "ok")
            err_cnt = sum(1 for _p, st in self._batch_results if st != "ok")
            self._on_log_queued(
                f"[Fila] Concluída! {ok_cnt} livro(s) traduzido(s) com sucesso, {err_cnt} com falha."
            )
            QMessageBox.information(
                self,
                "Fila Concluída",
                f"Tradução em lote concluída!\n\nSucesso: {ok_cnt}\nFalhas: {err_cnt}",
            )
            return
        next_path = self._batch_queue[self._batch_index]
        self._set_input_file(next_path)
        self._start_translation(from_queue=True)

    def _start_translation(self, _checked: bool = False, *, from_queue: bool = False) -> None:
        if not from_queue and len(self._batch_queue) > 1:
            self._batch_running = True
            self._batch_index = 0
            self._batch_results = []
            self._shared_queue_glossary = None
            self._refresh_queue_ui()
            self._set_input_file(self._batch_queue[0])

        if not self.selected_input_path or not os.path.exists(self.selected_input_path):
            QMessageBox.warning(
                self, "Arquivo necessário", "Selecione ou arraste um arquivo (.epub, .pdf, .mobi ou .azw3) primeiro."
            )
            return

        if not from_queue:
            warn_translated, warn_reason = is_likely_already_translated(self.selected_input_path)
            if warn_translated:
                reply = QMessageBox.question(
                    self,
                    "Arquivo já traduzido?",
                    f"{warn_reason}\n\nDeseja realmente traduzir este arquivo mesmo assim?",
                )
                if reply != QMessageBox.StandardButton.Yes:
                    self._batch_running = False
                    return

        try:
            engine = self.engine_combo.currentData()
            ollama_url = self._get_local_url("ollama_local", OllamaTranslator.DEFAULT_URL)
            lmstudio_url = self._get_local_url("lmstudio_local", LMStudioTranslator.DEFAULT_URL)
            model_name = self.model_combo.currentText().strip()
            provider_profile = self._effective_provider_profile(engine)

            if engine in ("openai_compat", "hybrid"):
                if not provider_profile:
                    QMessageBox.warning(
                        self,
                        "Perfil necessário",
                        "Selecione ou crie um perfil de provedor em 'Editar Perfis...'.",
                    )
                    return
            elif engine == "local_llm":
                if not provider_profile:
                    QMessageBox.warning(
                        self,
                        "Servidor local necessário",
                        "Selecione ou crie um servidor local em 'Editar Perfis...'.",
                    )
                    return
                if is_ollama_profile(provider_profile):
                    ol_base = (provider_profile.base_url or ollama_url).strip().rstrip("/")
                    if ol_base.endswith("/v1"):
                        ol_base = ol_base[:-3]
                    st = OllamaTranslator.check_status(ol_base)
                    if not st["online"]:
                        QMessageBox.warning(
                            self,
                            "Ollama Offline",
                            f"Ollama não está acessível em {ol_base}. Inicie o Ollama ou escolha outro motor.",
                        )
                        return
                    if not provider_profile.model and st.get("models"):
                        provider_profile = replace(provider_profile, model=st["models"][0])
                else:
                    st = OpenAICompatibleTranslator.check_status(
                        provider_profile.base_url,
                        provider_profile.get_api_key(),
                    )
                    if not st["online"]:
                        QMessageBox.warning(
                            self,
                            "Servidor Local Offline",
                            f"{provider_profile.name} não está acessível em {st['url']}. Inicie o servidor local ou escolha outro motor.",
                        )
                        return
                    if not provider_profile.model and st.get("models"):
                        provider_profile = replace(provider_profile, model=st["models"][0])

            chapter_range = self._selected_chapter_range()
            skip_non_narrative = self.chk_skip_non_narrative.isChecked()

            out_dir = self._persist_output_dir()
            base = os.path.basename(self.selected_input_path)
            stem, ext = os.path.splitext(base)
            ext = ext.lower()
            mobi_fmt = self.mobi_combo.currentData()
            out_ext = ext if ext not in (".mobi", ".azw3") else f".{mobi_fmt}"
            output_path = resolve_clean_output_path(out_dir, stem, out_ext, chapter_range=chapter_range)

            book_hash = self._get_selected_file_hash()
            active_glossary = load_book_glossary(book_hash)
            if self._batch_running and self.chk_share_queue_glossary.isChecked() and self._shared_queue_glossary:
                active_glossary.merge(self._shared_queue_glossary, overwrite=False)
            quick_notes = self.glossary_edit.toPlainText().strip()
            if quick_notes:
                quick_gloss = Glossary.from_text(quick_notes)
                active_glossary.merge(quick_gloss, overwrite=True)
            self._active_glossary = active_glossary
            if self._batch_running and self.chk_share_queue_glossary.isChecked():
                if self._shared_queue_glossary is None:
                    self._shared_queue_glossary = Glossary(
                        entries=list(active_glossary.entries),
                        global_rules=list(active_glossary.global_rules),
                    )
                else:
                    self._shared_queue_glossary.merge(active_glossary, overwrite=False)
                self._set_queue_item_status(self._batch_index, "🔄 Traduzindo")

            settings = {
                "engine": engine,
                "ollama_url": ollama_url,
                "ollama_model": (provider_profile.model if provider_profile else model_name) or "qwen2.5:7b",
                "lmstudio_url": lmstudio_url,
                "lmstudio_model": (provider_profile.model if provider_profile else model_name) or "local-model",
                "provider_profile": provider_profile,
                "editorial_ptbr": self.editorial_chk.isChecked(),
                "use_context": self.context_chk.isChecked(),
                "skip_non_narrative": skip_non_narrative,
                "strip_watermarks": self.strip_watermarks_chk.isChecked(),
                "auto_qa_fix": self.auto_qa_chk.isChecked(),
                "source_lang": self.source_combo.currentData(),
                "target_lang": self.target_combo.currentData(),
                "mobi_output_format": mobi_fmt,
                "bilingual": self.bilingual_check.isChecked(),
                "glossary": active_glossary,
                "quick_glossary": quick_notes,
                "auto_glossary": self.auto_glossary_chk.isChecked(),
                "book_hash": book_hash,
                "chapter_range": chapter_range,
            }
            self._last_run_settings = dict(settings)

            self.btn_start.setEnabled(False)
            self.btn_cancel.setEnabled(True)
            self.btn_export_partial.show()
            self.btn_open_book.hide()
            self.btn_show_file.hide()
            self.btn_send_calibre.hide()
            self.btn_save_as.hide()
            self.lbl_saved_path.hide()
            self.logs_edit.clear()
            self.progress_bar.setValue(0)
            self.lbl_step.setText("Iniciando...")
            self.lbl_metrics.setText("")
            self.last_output_path = None
            self.trans_started_at = time.monotonic()

            self.trans_worker = TranslationWorker(
                self.selected_input_path, output_path, settings, self.cache
            )
            self.trans_worker.progress_changed.connect(self._on_progress_queued)
            self.trans_worker.log_added.connect(self._on_log_queued)
            self.trans_worker.chapter_done.connect(self._on_chapter_done)
            self.trans_worker.glossary_updated.connect(lambda g: setattr(self, "_active_glossary", g))
            self.trans_worker.finished_ok.connect(self._on_translation_ok)
            self.trans_worker.cancelled.connect(self._on_translation_cancelled)
            self.trans_worker.failed.connect(self._on_translation_failed)
            self.trans_worker.start()
        except Exception as exc:
            self.btn_start.setEnabled(True)
            self.btn_cancel.setEnabled(False)
            self._on_log_queued(f"[Erro Inicialização] {exc}")
            QMessageBox.critical(
                self,
                "Erro ao Iniciar Tradução",
                f"Ocorreu um erro ao preparar a tradução:\n\n{exc}",
            )

    def _on_progress_changed(self, current: int, total: int, message: str) -> None:
        pct = max(0, min(100, int((current / max(1, total)) * 100)))
        self.progress_bar.setValue(pct)
        self.lbl_step.setText(message)
        elapsed = max(0.05, time.monotonic() - self.trans_started_at)
        if current > 0 and total > current:
            rate = current / elapsed
            eta = (total - current) / max(rate, 0.01)
            self.lbl_metrics.setText(
                f"{rate:.1f} blocos/s • Decorrido: {format_duration(elapsed)} • Restante: ~{format_duration(eta)}"
            )
        else:
            self.lbl_metrics.setText(f"Decorrido: {format_duration(elapsed)}")

    def _cancel_translation(self) -> None:
        if self.trans_worker and self.trans_worker.isRunning():
            self.btn_cancel.setEnabled(False)
            self.lbl_step.setText("Cancelando após o lote atual (salvando cache)...")
            self.trans_worker.request_cancel()
        if self._qa_worker and self._qa_worker.isRunning():
            self.btn_cancel.setEnabled(False)
            self.lbl_step.setText("Cancelando retradução QA após o lote atual (salvando cache)...")
            self._qa_worker.request_cancel()

    def _on_translation_ok(self, output_path: str) -> None:
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.btn_export_partial.hide()
        self.progress_bar.setValue(100)
        elapsed = time.monotonic() - self.trans_started_at
        self.lbl_step.setText("Tradução concluída com sucesso!")
        self.lbl_metrics.setText(f"Tempo total: {format_duration(elapsed)}")
        self.last_output_path = output_path
        self.lbl_saved_path.setText(f"Salvo em: {output_path}")
        self.lbl_saved_path.show()
        self.btn_open_book.show()
        self.btn_show_file.show()
        if find_calibredb():
            self.btn_send_calibre.setEnabled(True)
            self.btn_send_calibre.setText("Enviar p/ Calibre")
            self.btn_send_calibre.show()
        else:
            self.btn_send_calibre.hide()
        self.btn_save_as.show()
        self.refresh_status()
        self._refresh_recent_books()

        if self._batch_running:
            self._batch_results.append((self.selected_input_path or output_path, "ok"))
            self._set_queue_item_status(self._batch_index, "✅ Concluído")
            if self.chk_share_queue_glossary.isChecked() and self._active_glossary:
                if self._shared_queue_glossary is None:
                    self._shared_queue_glossary = Glossary(
                        entries=list(self._active_glossary.entries),
                        global_rules=list(self._active_glossary.global_rules),
                    )
                else:
                    self._shared_queue_glossary.merge(self._active_glossary, overwrite=False)
            if self._batch_index + 1 < len(self._batch_queue):
                self._start_next_queued_book()
                return
            self._batch_running = False
            ok_cnt = sum(1 for _p, st in self._batch_results if st == "ok")
            err_cnt = sum(1 for _p, st in self._batch_results if st != "ok")
            self._on_log_queued(
                f"[Fila] Todos os livros concluídos! Sucesso: {ok_cnt}, Falhas: {err_cnt}."
            )

        # QA check over actually translated ("done") chapters only
        try:
            book_hash = self._get_selected_file_hash()
            latest_job = self.job_store.get_latest_job(book_hash)
            if latest_job:
                job_id = latest_job["job_id"]
                segments = self.job_store.get_segments_by_status(job_id, ("done",))
                if segments:
                    keys = [s["cache_key"] for s in segments]
                    cached = self.cache.get_many(keys)
                    manual_keys = self.cache.get_manual_keys(keys)
                    seg_tuples = [
                        (s["cache_key"], s["source_text"], cached.get(s["cache_key"]) or "")
                        for s in segments
                        if s["cache_key"] not in manual_keys
                    ]
                    qa_res = run_qa_batch(seg_tuples, glossary=getattr(self, "_active_glossary", None))
                    if qa_res["total_problematic"] > 0:
                        chapter_by_key = {s["cache_key"]: s["chapter"] for s in segments}
                        for p in qa_res["problematic"]:
                            p["chapter"] = chapter_by_key.get(p["cache_key"])
                        self._qa_problematic_segments = qa_res["problematic"]
                        problematic_keys = {p["cache_key"] for p in qa_res["problematic"]}
                        self._qa_affected_chapters = sorted({
                            s["chapter"] for s in segments
                            if s["cache_key"] in problematic_keys
                        })
                        self._qa_current_job_id = job_id
                        issues_summary = ", ".join(f"{k}: {v}" for k, v in qa_res["issue_counts"].items())
                        self.logs_edit.appendPlainText(
                            f"[QA] Detectados {qa_res['total_problematic']} segmentos problemáticos em {len(self._qa_affected_chapters)} capítulos ({issues_summary})."
                        )
                        self.btn_retranslate_qa.setText(f"Inspecionar / Retraduzir QA ({qa_res['total_problematic']})")
                        self.btn_retranslate_qa.show()
                    else:
                        self._qa_problematic_segments = []
                        self._qa_affected_chapters = []
                        self.btn_retranslate_qa.hide()
                        self.logs_edit.appendPlainText(
                            f"[QA] Validação concluída: 100% dos {qa_res['total_checked']} segmentos conformes!"
                        )
        except Exception as exc:
            self.logs_edit.appendPlainText(f"[QA] Aviso: não foi possível executar QA automático: {exc}")

    def _open_qa_dialog(self) -> None:
        if not self._qa_problematic_segments:
            return
        chapter_labels: dict[int, str] = {}
        if getattr(self, "_qa_current_job_id", None):
            try:
                for ch in self.job_store.get_chapters(self._qa_current_job_id):
                    chapter_labels[int(ch["chapter"])] = ch.get("title") or f"Cap. {ch['chapter'] + 1}"
            except Exception:
                pass
        dlg = QAInspectionDialog(
            problematic_segments=self._qa_problematic_segments,
            chapter_labels=chapter_labels,
            cache=self.cache,
            parent=self,
        )
        accepted = dlg.exec() == QDialog.DialogCode.Accepted
        if accepted and dlg.selected_segments:
            self._retranslate_qa(selected_segments=dlg.selected_segments)
        elif dlg.manual_edits_count > 0:
            self._on_log_queued(
                f"[QA] {dlg.manual_edits_count} edição(ões) manual(is) salva(s) no cache. Reconstruindo livro..."
            )
            self._retranslate_qa(selected_segments=[])

    def _retranslate_qa(self, selected_segments: Optional[list[dict[str, Any]]] = None) -> None:
        target_segments = (
            list(selected_segments)
            if selected_segments is not None
            else list(self._qa_problematic_segments)
        )
        if selected_segments is None and not target_segments:
            return
        if not self.selected_input_path or not os.path.exists(self.selected_input_path):
            QMessageBox.warning(self, "Arquivo necessário", "Selecione o arquivo original do livro primeiro.")
            return
        if self._qa_worker and self._qa_worker.isRunning():
            return

        settings = dict(self._last_run_settings) if self._last_run_settings else {
            "engine": self.engine_combo.currentData(),
            "ollama_url": self._get_local_url("ollama_local", OllamaTranslator.DEFAULT_URL),
            "ollama_model": self.model_combo.currentText().strip() or "qwen2.5:7b",
            "lmstudio_url": self._get_local_url("lmstudio_local", LMStudioTranslator.DEFAULT_URL),
            "lmstudio_model": self.model_combo.currentText().strip() or "local-model",
            "provider_profile": self._effective_provider_profile(self.engine_combo.currentData()),
            "editorial_ptbr": self.editorial_chk.isChecked(),
            "use_context": self.context_chk.isChecked(),
            "skip_non_narrative": self.chk_skip_non_narrative.isChecked(),
            "strip_watermarks": self.strip_watermarks_chk.isChecked(),
            "auto_qa_fix": self.auto_qa_chk.isChecked(),
            "source_lang": self.source_combo.currentData(),
            "target_lang": self.target_combo.currentData(),
            "mobi_output_format": self.mobi_combo.currentData(),
            "bilingual": self.bilingual_check.isChecked(),
            "glossary": self._active_glossary or load_book_glossary(self._get_selected_file_hash()),
            "chapter_range": self._selected_chapter_range(),
        }

        out_path = self.last_output_path
        if not out_path:
            out_dir = self._persist_output_dir()
            base = os.path.basename(self.selected_input_path)
            stem, ext = os.path.splitext(base)
            ext = ext.lower()
            mobi_fmt = settings.get("mobi_output_format", "mobi")
            out_ext = ext if ext not in (".mobi", ".azw3") else f".{mobi_fmt}"
            out_path = resolve_clean_output_path(out_dir, stem, out_ext, chapter_range=settings.get("chapter_range"))

        count_probs = len(target_segments)
        self.btn_retranslate_qa.hide()
        self.btn_start.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.btn_export_partial.hide()
        self.progress_bar.setValue(0)
        self.lbl_step.setText(
            f"QA Cirúrgico: preparando {count_probs} trecho(s)..."
            if count_probs > 0
            else "QA: reconstruindo arquivo com edições manuais..."
        )
        self.lbl_metrics.setText("")
        self.trans_started_at = time.monotonic()

        self._qa_worker = QARetranslateWorker(
            input_path=self.selected_input_path,
            output_path=out_path,
            settings=settings,
            cache=self.cache,
            problematic_segments=target_segments,
        )
        self._qa_worker.progress_changed.connect(self._on_progress_queued)
        self._qa_worker.log_added.connect(self._on_log_queued)
        self._qa_worker.finished_ok.connect(self._on_translation_ok)
        self._qa_worker.cancelled.connect(self._on_translation_cancelled)
        self._qa_worker.failed.connect(self._on_translation_failed)
        self._qa_worker.start()

    def _on_translation_cancelled(self) -> None:
        self._batch_running = False
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.btn_export_partial.hide()
        self.lbl_step.setText("Pausado/Cancelado — progresso salvo no cache.")
        self.refresh_status()
        self._refresh_recent_books()

    def _on_translation_failed(self, err: str) -> None:
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.btn_export_partial.hide()
        self.lbl_step.setText(f"Erro: {err}")
        if self._batch_running:
            self._batch_results.append((self.selected_input_path or "", f"error: {err}"))
            self._set_queue_item_status(self._batch_index, "❌ Falhou")
            self._on_log_queued(f"[Fila] Erro no livro {self._batch_index + 1}: {err}. Avançando para o próximo...")
            self._start_next_queued_book()
            return
        QMessageBox.critical(self, "Erro na tradução", err)
        self.refresh_status()

    def _save_copy_as(self) -> None:
        if not self.last_output_path or not os.path.exists(self.last_output_path):
            return
        ext = os.path.splitext(self.last_output_path)[1].lstrip(".")
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Salvar cópia do livro traduzido",
            self.last_output_path,
            f"Arquivo {ext.upper()} (*.{ext});;Todos os arquivos (*.*)",
        )
        if chosen and os.path.abspath(chosen) != os.path.abspath(self.last_output_path):
            shutil.copy2(self.last_output_path, chosen)
            self.lbl_saved_path.setText(f"Cópia salva em: {chosen}")

    def _open_translated_book(self) -> None:
        if not self.last_output_path or not os.path.exists(self.last_output_path):
            QMessageBox.warning(self, "Arquivo indisponível", "O arquivo traduzido não foi encontrado no disco.")
            return
        try:
            if hasattr(os, "startfile"):
                os.startfile(os.path.abspath(self.last_output_path))
            else:
                QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(self.last_output_path)))
        except Exception as exc:
            QMessageBox.critical(self, "Erro ao abrir livro", f"Não foi possível abrir o livro:\n\n{exc}")

    def _send_to_calibre(self) -> None:
        if not self.last_output_path or not os.path.exists(self.last_output_path):
            QMessageBox.warning(self, "Arquivo indisponível", "O arquivo traduzido não foi encontrado para envio.")
            return
        if self._calibre_worker and self._calibre_worker.isRunning():
            return
        self.btn_send_calibre.setEnabled(False)
        self.btn_send_calibre.setText("Enviando p/ Calibre...")
        self._calibre_worker = CalibreAddWorker(self.last_output_path)
        self._calibre_worker.add_finished.connect(self._on_calibre_finished)
        self._calibre_worker.start()

    def _on_calibre_finished(self, ok: bool, msg: str) -> None:
        self.btn_send_calibre.setEnabled(True)
        self.btn_send_calibre.setText("Enviar p/ Calibre")
        if ok:
            self.logs_edit.appendPlainText(f"[Calibre] {msg}")
            QMessageBox.information(self, "Calibre", f"Livro enviado para a biblioteca do Calibre!\n\n{msg}")
        else:
            self.logs_edit.appendPlainText(f"[Calibre Erro] {msg}")
            QMessageBox.warning(self, "Falha ao enviar p/ Calibre", msg)

    def closeEvent(self, event) -> None:
        for worker in (self.trans_worker, self._qa_worker):
            if worker and worker.isRunning():
                worker.request_cancel()
                worker.wait(5000)
        try:
            self.job_store.close()
        except Exception:
            pass
        try:
            self.cache.close()
        except Exception:
            pass
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    apply_dark_palette(app)
    app.setStyleSheet(DARK_STYLESHEET)
    icon_path = get_asset_path("app_icon.ico")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
