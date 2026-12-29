"""PySide6 dialogs: ProviderConfigDialog, PreviewDialog, BookGlossaryDialog, and QAInspectionDialog."""

from __future__ import annotations

import os
from typing import Any, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from book_analyzer import clean_glossary_entries
from glossary import Glossary, GlossaryEntry, load_book_glossary, save_book_glossary
from providers import (
    ProviderProfile,
    is_local_profile,
    load_profiles,
    reset_default_profiles,
    save_profiles,
)
from translator_engine import TranslationCache
from ui.theme import install_no_wheel_filters
from ui.workers import AIClassifyWorker, BookAnalysisWorker, FetchModelsWorker


class ProviderConfigDialog(QDialog):
    """Dialog for configuring OpenAI-compatible and cloud LLM providers."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Gerenciar Perfis de Provedores de IA (/v1)")
        self.resize(780, 620)
        self.profiles: list[ProviderProfile] = load_profiles()
        self.current_index: int = -1
        self._init_ui()
        self._load_list()

    def _init_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        content_layout = QHBoxLayout()

        left_layout = QVBoxLayout()
        self.list_widget = QListWidget()
        self.list_widget.currentRowChanged.connect(self._on_profile_selected)
        left_layout.addWidget(self.list_widget)

        btns_list_row = QHBoxLayout()
        self.btn_new = QPushButton("Novo Perfil")
        self.btn_new.clicked.connect(self._create_new_profile)
        self.btn_delete = QPushButton("Excluir")
        self.btn_delete.clicked.connect(self._delete_profile)
        self.btn_reset = QPushButton("Padrões")
        self.btn_reset.clicked.connect(self._reset_defaults)
        btns_list_row.addWidget(self.btn_new)
        btns_list_row.addWidget(self.btn_delete)
        btns_list_row.addWidget(self.btn_reset)
        left_layout.addLayout(btns_list_row)
        content_layout.addLayout(left_layout, 1)

        form_group = QGroupBox("Configurações do Perfil")
        form_layout = QFormLayout(form_group)
        form_layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.edit_name = QLineEdit()
        self.edit_url = QLineEdit()
        self.edit_key = QLineEdit()
        self.edit_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.chk_show_key = QCheckBox("Exibir chave")
        self.chk_show_key.toggled.connect(
            lambda shown: self.edit_key.setEchoMode(
                QLineEdit.EchoMode.Normal if shown else QLineEdit.EchoMode.Password
            )
        )
        key_layout = QHBoxLayout()
        key_layout.addWidget(self.edit_key, 1)
        key_layout.addWidget(self.chk_show_key)

        model_layout = QHBoxLayout()
        self.combo_model = QComboBox()
        self.combo_model.setEditable(True)
        self.btn_fetch_models = QPushButton("Buscar Modelos")
        self.btn_fetch_models.clicked.connect(self._fetch_models)
        model_layout.addWidget(self.combo_model, 1)
        model_layout.addWidget(self.btn_fetch_models)

        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(1, 16)
        self.spin_workers.setValue(1)

        self.spin_temp = QDoubleSpinBox()
        self.spin_temp.setRange(0.0, 1.0)
        self.spin_temp.setSingleStep(0.05)
        self.spin_temp.setValue(0.2)

        self.spin_batch_items = QSpinBox()
        self.spin_batch_items.setRange(1, 200)
        self.spin_batch_items.setValue(16)

        self.spin_batch_chars = QSpinBox()
        self.spin_batch_chars.setRange(500, 40000)
        self.spin_batch_chars.setSingleStep(500)
        self.spin_batch_chars.setValue(2800)

        self.chk_compact = QCheckBox("Formato compacto [[N]] (mais rápido e econômico)")

        self.combo_reasoning = QComboBox()
        self.combo_reasoning.addItem("Padrão do modelo", "")
        self.combo_reasoning.addItem("Desligado (none — mais rápido)", "none")
        self.combo_reasoning.addItem("Mínimo (minimal)", "minimal")
        self.combo_reasoning.addItem("Baixo (low)", "low")

        self.edit_ns = QLineEdit()

        form_layout.addRow("Nome:", self.edit_name)
        form_layout.addRow("URL Base (/v1):", self.edit_url)
        form_layout.addRow("Chave de API:", key_layout)
        form_layout.addRow("Modelo:", model_layout)
        form_layout.addRow("Concorrência (workers):", self.spin_workers)
        form_layout.addRow("Máx. blocos por lote:", self.spin_batch_items)
        form_layout.addRow("Máx. caracteres por lote:", self.spin_batch_chars)
        form_layout.addRow("Raciocínio (Gemini/OpenAI):", self.combo_reasoning)
        form_layout.addRow("", self.chk_compact)
        form_layout.addRow("Temperatura:", self.spin_temp)
        form_layout.addRow("Namespace do Cache:", self.edit_ns)

        content_layout.addWidget(form_group, 2)
        main_layout.addLayout(content_layout, 1)

        bottom_row = QHBoxLayout()
        bottom_row.addStretch(1)
        self.btn_save = QPushButton("Salvar e Fechar")
        self.btn_save.setObjectName("btnPrimary")
        self.btn_save.clicked.connect(self._save_and_close)
        self.btn_cancel = QPushButton("Cancelar")
        self.btn_cancel.clicked.connect(self.reject)
        bottom_row.addWidget(self.btn_save)
        bottom_row.addWidget(self.btn_cancel)
        main_layout.addLayout(bottom_row)
        install_no_wheel_filters(self)

    def _load_list(self) -> None:
        self.list_widget.clear()
        for p in self.profiles:
            self.list_widget.addItem(f"{p.name} ({p.model})")
        if self.profiles:
            self.list_widget.setCurrentRow(0)

    def _save_current_fields_to_profile(self) -> None:
        if 0 <= self.current_index < len(self.profiles):
            p = self.profiles[self.current_index]
            p.name = self.edit_name.text().strip() or p.name
            p.base_url = self.edit_url.text().strip() or p.base_url
            raw_model = self.combo_model.currentText().strip().removeprefix("models/")
            p.model = raw_model or p.model
            p.workers = self.spin_workers.value()
            p.max_batch_items = self.spin_batch_items.value()
            p.max_batch_chars = self.spin_batch_chars.value()
            p.compact_format = self.chk_compact.isChecked()
            p.reasoning_effort = str(self.combo_reasoning.currentData() or "")
            p.temperature = self.spin_temp.value()
            p.cache_namespace = self.edit_ns.text().strip() or p.cache_namespace
            key = self.edit_key.text()
            p.set_api_key(key)

    def _on_profile_selected(self, row: int) -> None:
        if row == self.current_index:
            return
        self._save_current_fields_to_profile()
        self.current_index = row
        if 0 <= row < len(self.profiles):
            p = self.profiles[row]
            self.edit_name.setText(p.name)
            self.edit_url.setText(p.base_url)
            self.edit_key.setText(p.get_api_key())
            self.combo_model.clear()
            if p.model:
                self.combo_model.addItem(p.model)
                self.combo_model.setCurrentText(p.model)
            self.spin_workers.setValue(p.workers)
            self.spin_batch_items.setValue(max(1, min(200, int(getattr(p, "max_batch_items", 16)))))
            self.spin_batch_chars.setValue(max(500, min(40000, int(getattr(p, "max_batch_chars", 2800)))))
            self.chk_compact.setChecked(bool(getattr(p, "compact_format", False)))
            r_eff = (getattr(p, "reasoning_effort", "") or "").strip().lower()
            r_idx = self.combo_reasoning.findData(r_eff)
            self.combo_reasoning.setCurrentIndex(r_idx if r_idx >= 0 else 0)
            self.spin_temp.setValue(p.temperature)
            self.edit_ns.setText(p.cache_namespace)

    def _create_new_profile(self) -> None:
        self._save_current_fields_to_profile()
        import uuid
        new_id = f"custom_{uuid.uuid4().hex[:6]}"
        p = ProviderProfile(
            id=new_id,
            name="Novo Provedor",
            base_url="https://api.openai.com/v1",
            model="gpt-4o-mini",
            cache_namespace=new_id,
            workers=2,
            max_batch_items=30,
            max_batch_chars=6000,
            is_custom=True,
            compact_format=True,
        )
        self.profiles.append(p)
        self._load_list()
        self.list_widget.setCurrentRow(len(self.profiles) - 1)

    def _delete_profile(self) -> None:
        if 0 <= self.current_index < len(self.profiles):
            p = self.profiles[self.current_index]
            p.set_api_key("")
            del self.profiles[self.current_index]
            self.current_index = -1
            self._load_list()

    def _reset_defaults(self) -> None:
        reply = QMessageBox.question(
            self,
            "Restaurar Padrões",
            "Deseja restaurar a lista de perfis para os padrões de fábrica?",
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.profiles = reset_default_profiles()
            self.current_index = -1
            self._load_list()

    def _fetch_models(self) -> None:
        url = self.edit_url.text().strip()
        key = self.edit_key.text().strip()
        if not url:
            QMessageBox.warning(self, "Aviso", "Informe a URL Base primeiro.")
            return
        if getattr(self, "_fetch_worker", None) and self._fetch_worker.isRunning():
            return
        self.btn_fetch_models.setEnabled(False)
        self.btn_fetch_models.setText("Buscando...")
        self._fetch_worker = FetchModelsWorker(url, key)

        def _on_models(models: list) -> None:
            self.btn_fetch_models.setEnabled(True)
            self.btn_fetch_models.setText("Buscar Modelos")
            if models:
                prev = self.combo_model.currentText()
                self.combo_model.clear()
                self.combo_model.addItems(models)
                if prev and prev in models:
                    self.combo_model.setCurrentText(prev)
                QMessageBox.information(
                    self, "Sucesso", f"{len(models)} modelo(s) encontrado(s)!"
                )
            else:
                QMessageBox.warning(
                    self, "Aviso", "Nenhum modelo retornado ou servidor inacessível."
                )

        def _on_err(err: str) -> None:
            self.btn_fetch_models.setEnabled(True)
            self.btn_fetch_models.setText("Buscar Modelos")
            QMessageBox.warning(self, "Aviso", f"Erro ao buscar modelos: {err}")

        self._fetch_worker.models_ready.connect(_on_models)
        self._fetch_worker.fetch_error.connect(_on_err)
        self._fetch_worker.start()

    def _save_and_close(self) -> None:
        self._save_current_fields_to_profile()
        save_profiles(self.profiles)
        self.accept()


class PreviewDialog(QDialog):
    def __init__(
        self,
        orig_text: str,
        trans_text: str,
        latency_ms: float,
        tps: Optional[float],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Prévia de Tradução (1 Parágrafo)")
        self.resize(760, 480)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        top_row = QHBoxLayout()
        lbl_info = QLabel("<b>Prévia de teste • Nenhum dado foi gravado no cache SQLite</b>")
        lbl_info.setStyleSheet("color: #38bdf8;")
        top_row.addWidget(lbl_info)
        top_row.addStretch(1)

        speed_str = f" • ~{tps:.1f} tokens/s" if tps and tps > 0 else ""
        lbl_metrics = QLabel(f"Latência: {latency_ms:.0f} ms{speed_str}")
        lbl_metrics.setStyleSheet(
            "background: #162032; border: 1px solid #10b981; border-radius: 8px; padding: 4px 10px; color: #a3e635; font-weight: 600;"
        )
        top_row.addWidget(lbl_metrics)
        layout.addLayout(top_row)

        splitter = QSplitter(Qt.Orientation.Vertical)

        group_orig = QGroupBox("Texto Original:")
        layout_orig = QVBoxLayout(group_orig)
        edit_orig = QTextEdit()
        edit_orig.setPlainText(orig_text)
        edit_orig.setReadOnly(True)
        layout_orig.addWidget(edit_orig)
        splitter.addWidget(group_orig)

        group_trans = QGroupBox("Texto Traduzido:")
        layout_trans = QVBoxLayout(group_trans)
        edit_trans = QTextEdit()
        edit_trans.setPlainText(trans_text)
        edit_trans.setReadOnly(True)
        layout_trans.addWidget(edit_trans)
        splitter.addWidget(group_trans)

        layout.addWidget(splitter, 1)

        bottom_row = QHBoxLayout()
        bottom_row.addStretch(1)
        btn_close = QPushButton("Fechar")
        btn_close.clicked.connect(self.accept)
        bottom_row.addWidget(btn_close)
        layout.addLayout(bottom_row)


class BookGlossaryDialog(QDialog):
    """Interactive pre-translation decision panel for book glossary management."""

    def __init__(
        self,
        book_path: str,
        book_hash: str,
        parent: Optional[QWidget] = None,
        active_profile: Optional[ProviderProfile] = None,
    ) -> None:
        super().__init__(parent)
        self.book_path = book_path
        self.book_hash = book_hash
        self.active_profile = active_profile
        self.glossary: Glossary = load_book_glossary(book_hash)
        self.analysis_result = None
        self.setWindowTitle("Glossário Estruturado do Livro")
        self.resize(880, 560)
        self._init_ui()
        self._load_table()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)

        top_row = QHBoxLayout()
        base_name = os.path.basename(self.book_path)
        self.lbl_info = QLabel(f"<b>Livro:</b> {base_name}")
        self.lbl_info.setStyleSheet("color: #38bdf8;")
        top_row.addWidget(self.lbl_info)
        top_row.addStretch(1)

        self.btn_analyze = QPushButton("1. Analisar Livro (Estatístico)")
        self.btn_analyze.clicked.connect(self._run_analysis)
        self.btn_ai_classify = QPushButton("2. Classificar com IA")
        self.btn_ai_classify.clicked.connect(self._run_ai_classification)
        self.btn_bulk = QPushButton("Aplicar em Massa...")
        self.btn_bulk.clicked.connect(self._apply_bulk_strategy)

        top_row.addWidget(self.btn_analyze)
        top_row.addWidget(self.btn_ai_classify)
        top_row.addWidget(self.btn_bulk)
        layout.addLayout(top_row)

        self.table = QTableWidget()
        self.table.setColumnCount(7)
        self.table.setHorizontalHeaderLabels([
            "Termo Original (Source)",
            "Freq.",
            "Categoria",
            "Estratégia",
            "Tradução (Target)",
            "Gênero",
            "Nota",
        ])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, 1)

        btn_row_table = QHBoxLayout()
        self.btn_add_term = QPushButton("+ Adicionar Termo")
        self.btn_add_term.clicked.connect(self._add_term)
        self.btn_remove_term = QPushButton("- Remover Selecionado")
        self.btn_remove_term.clicked.connect(self._remove_term)
        self.btn_clean_noise = QPushButton("Limpar Ruído")
        self.btn_clean_noise.setToolTip(
            "Remove palavras genéricas, watermarks e termos soltos que conflitam com nomes compostos 'keep'"
        )
        self.btn_clean_noise.clicked.connect(self._clean_noise)
        btn_row_table.addWidget(self.btn_add_term)
        btn_row_table.addWidget(self.btn_remove_term)
        btn_row_table.addWidget(self.btn_clean_noise)
        btn_row_table.addStretch(1)
        layout.addLayout(btn_row_table)

        bottom_row = QHBoxLayout()
        self.btn_export = QPushButton("Exportar p/ Série...")
        self.btn_export.clicked.connect(self._export_series)
        self.btn_import = QPushButton("Importar de Série...")
        self.btn_import.clicked.connect(self._import_series)
        bottom_row.addWidget(self.btn_export)
        bottom_row.addWidget(self.btn_import)
        bottom_row.addStretch(1)

        self.btn_save = QPushButton("Salvar Glossário")
        self.btn_save.setObjectName("btnPrimary")
        self.btn_save.clicked.connect(self._save_and_close)
        self.btn_cancel = QPushButton("Cancelar")
        self.btn_cancel.clicked.connect(self.reject)
        bottom_row.addWidget(self.btn_save)
        bottom_row.addWidget(self.btn_cancel)
        layout.addLayout(bottom_row)
        install_no_wheel_filters(self)

    def _load_table(self) -> None:
        self.table.setRowCount(0)
        for entry in self.glossary.entries:
            self._add_row_for_entry(entry, freq=1)

    def _add_row_for_entry(self, entry: GlossaryEntry, freq: int = 1) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)

        item_src = QTableWidgetItem(entry.source)
        item_freq = QTableWidgetItem(str(freq))
        item_freq.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        combo_cat = QComboBox()
        for cat in ["person", "place", "technique", "idiom", "term"]:
            combo_cat.addItem(cat, cat)
        if entry.category in ["person", "place", "technique", "idiom", "term"]:
            combo_cat.setCurrentText(entry.category)

        combo_strat = QComboBox()
        combo_strat.addItem("keep (manter original)", "keep")
        combo_strat.addItem("translate (traduzir)", "translate")
        combo_strat.addItem("adapt (adaptar)", "adapt")
        if entry.strategy in ("keep", "translate", "adapt"):
            idx = 0 if entry.strategy == "keep" else (1 if entry.strategy == "translate" else 2)
            combo_strat.setCurrentIndex(idx)

        edit_tgt = QLineEdit(entry.target)

        combo_gen = QComboBox()
        combo_gen.addItem("—", "")
        combo_gen.addItem("m (masc.)", "m")
        combo_gen.addItem("f (fem.)", "f")
        if entry.gender in ("m", "f"):
            combo_gen.setCurrentIndex(1 if entry.gender == "m" else 2)

        edit_note = QLineEdit(entry.note)

        filt = getattr(self, "_no_wheel_filter", None)
        if filt is not None:
            for cb in (combo_cat, combo_strat, combo_gen):
                cb.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                cb.installEventFilter(filt)

        self.table.setItem(row, 0, item_src)
        self.table.setItem(row, 1, item_freq)
        self.table.setCellWidget(row, 2, combo_cat)
        self.table.setCellWidget(row, 3, combo_strat)
        self.table.setCellWidget(row, 4, edit_tgt)
        self.table.setCellWidget(row, 5, combo_gen)
        self.table.setCellWidget(row, 6, edit_note)

    def _run_analysis(self) -> None:
        if getattr(self, "_analysis_worker", None) and self._analysis_worker.isRunning():
            return
        self.btn_analyze.setEnabled(False)
        self.btn_analyze.setText("Analisando livro...")
        self._analysis_worker = BookAnalysisWorker(self.book_path, top_limit=300)

        def _on_ready(res: Any) -> None:
            self.btn_analyze.setEnabled(True)
            self.btn_analyze.setText("1. Analisar Livro (Estatístico)")
            self.analysis_result = res
            existing_sources = {
                self.table.item(r, 0).text().strip().lower()
                for r in range(self.table.rowCount())
                if self.table.item(r, 0)
            }
            added = 0
            for term_occ in res.top_terms:
                if term_occ.term.lower() not in existing_sources:
                    strat = "keep" if term_occ.category_hint == "person" else "translate"
                    tgt = term_occ.term if strat == "keep" else ""
                    entry = GlossaryEntry(
                        source=term_occ.term,
                        target=tgt,
                        strategy=strat,
                        category=term_occ.category_hint,
                    )
                    self._add_row_for_entry(entry, freq=term_occ.frequency)
                    existing_sources.add(term_occ.term.lower())
                    added += 1
            QMessageBox.information(
                self, "Análise Concluída", f"Foram adicionados {added} termos/entidades detectados no livro!"
            )

        def _on_err(err: str) -> None:
            self.btn_analyze.setEnabled(True)
            self.btn_analyze.setText("1. Analisar Livro (Estatístico)")
            QMessageBox.critical(self, "Erro na Análise", f"Falha ao analisar livro: {err}")

        self._analysis_worker.analysis_ready.connect(_on_ready)
        self._analysis_worker.analysis_error.connect(_on_err)
        self._analysis_worker.start()

    def _run_ai_classification(self) -> None:
        if not self.analysis_result:
            QMessageBox.warning(self, "Aviso", "Execute a análise estatística primeiro (Passo 1).")
            return
        if getattr(self, "_classify_worker", None) and self._classify_worker.isRunning():
            return
        profiles = load_profiles()
        if not profiles and not self.active_profile:
            QMessageBox.warning(self, "Aviso", "Nenhum perfil de IA configurado.")
            return

        active_prof = self.active_profile or next((p for p in profiles if not is_local_profile(p)), profiles[0])
        self.btn_ai_classify.setEnabled(False)
        self.btn_ai_classify.setText("Classificando com IA...")
        self._classify_worker = AIClassifyWorker(self.analysis_result, active_prof, top_n=150)

        def _on_classified(classified: list) -> None:
            self.btn_ai_classify.setEnabled(True)
            self.btn_ai_classify.setText("2. Classificar com IA")
            if not classified:
                QMessageBox.warning(self, "Aviso", "A IA não retornou classificações.")
                return

            class_map = {e.source.lower(): e for e in classified}
            for r in range(self.table.rowCount()):
                src_item = self.table.item(r, 0)
                if not src_item:
                    continue
                src = src_item.text().strip().lower()
                if src in class_map:
                    match = class_map[src]
                    cat_widget = self.table.cellWidget(r, 2)
                    if isinstance(cat_widget, QComboBox) and match.category:
                        cat_widget.setCurrentText(match.category)
                    strat_widget = self.table.cellWidget(r, 3)
                    if isinstance(strat_widget, QComboBox) and match.strategy:
                        idx = 0 if match.strategy == "keep" else (1 if match.strategy == "translate" else 2)
                        strat_widget.setCurrentIndex(idx)
                    tgt_widget = self.table.cellWidget(r, 4)
                    if isinstance(tgt_widget, QLineEdit) and match.target:
                        tgt_widget.setText(match.target)
                    gen_widget = self.table.cellWidget(r, 5)
                    if isinstance(gen_widget, QComboBox) and match.gender:
                        idx = 1 if match.gender == "m" else (2 if match.gender == "f" else 0)
                        gen_widget.setCurrentIndex(idx)

            QMessageBox.information(
                self, "Sucesso", f"{len(classified)} termos foram classificados pela IA!"
            )

        def _on_err(err: str) -> None:
            self.btn_ai_classify.setEnabled(True)
            self.btn_ai_classify.setText("2. Classificar com IA")
            QMessageBox.critical(self, "Erro na Classificação", f"Falha ao chamar IA: {err}")

        self._classify_worker.classify_ready.connect(_on_classified)
        self._classify_worker.classify_error.connect(_on_err)
        self._classify_worker.start()

    def _apply_bulk_strategy(self) -> None:
        cat, ok = QInputDialog.getItem(
            self,
            "Aplicar Estratégia em Massa",
            "Selecione a categoria alvo:",
            ["person", "place", "technique", "idiom", "term"],
            0,
            False,
        )
        if not ok:
            return
        strat, ok = QInputDialog.getItem(
            self,
            "Aplicar Estratégia em Massa",
            f"Definir estratégia para todos da categoria '{cat}':",
            ["keep (manter original)", "translate (traduzir)", "adapt (adaptar)"],
            0,
            False,
        )
        if not ok:
            return
        target_idx = 0 if "keep" in strat else (1 if "translate" in strat else 2)
        count = 0
        for r in range(self.table.rowCount()):
            cat_widget = self.table.cellWidget(r, 2)
            strat_widget = self.table.cellWidget(r, 3)
            if isinstance(cat_widget, QComboBox) and cat_widget.currentText() == cat:
                if isinstance(strat_widget, QComboBox):
                    strat_widget.setCurrentIndex(target_idx)
                    count += 1
        QMessageBox.information(self, "Aplicado", f"Estratégia aplicada a {count} termos da categoria '{cat}'.")

    def _add_term(self) -> None:
        entry = GlossaryEntry(source="Novo Termo", target="", strategy="translate")
        self._add_row_for_entry(entry, freq=1)

    def _remove_term(self) -> None:
        selected_rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        for r in selected_rows:
            self.table.removeRow(r)

    def _clean_noise(self) -> None:
        entries = self._collect_entries()
        cleaned, removed, normalized = clean_glossary_entries(entries)
        self.glossary.entries = cleaned
        self._load_table()
        QMessageBox.information(
            self,
            "Limpeza de Glossário",
            f"Removidos {removed} termo(s) genérico(s)/conflitante(s) e normalizados {normalized} termo(s) idênticos para 'keep'.\n"
            f"Restaram {len(cleaned)} termo(s) de alto sinal. Clique em 'Salvar Glossário' para aplicar.",
        )

    def _collect_entries(self) -> list[GlossaryEntry]:
        entries: list[GlossaryEntry] = []
        for r in range(self.table.rowCount()):
            src_item = self.table.item(r, 0)
            if not src_item or not src_item.text().strip():
                continue
            src = src_item.text().strip()
            cat_widget = self.table.cellWidget(r, 2)
            cat = cat_widget.currentText() if isinstance(cat_widget, QComboBox) else ""
            strat_widget = self.table.cellWidget(r, 3)
            strat = strat_widget.currentData() if isinstance(strat_widget, QComboBox) else "translate"
            tgt_widget = self.table.cellWidget(r, 4)
            tgt = tgt_widget.text().strip() if isinstance(tgt_widget, QLineEdit) else ""
            if not tgt and strat == "keep":
                tgt = src
            gen_widget = self.table.cellWidget(r, 5)
            gen = gen_widget.currentData() if isinstance(gen_widget, QComboBox) else ""
            note_widget = self.table.cellWidget(r, 6)
            note = note_widget.text().strip() if isinstance(note_widget, QLineEdit) else ""
            entries.append(GlossaryEntry(
                source=src,
                target=tgt,
                strategy=strat,
                category=cat,
                gender=gen,
                note=note,
            ))
        return entries

    def _export_series(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar Glossário de Série", "serie_glossario.json", "Arquivos JSON (*.json)"
        )
        if path:
            entries = self._collect_entries()
            g = Glossary(entries=entries, global_rules=self.glossary.global_rules)
            with open(path, "w", encoding="utf-8") as f:
                f.write(g.to_json())
            QMessageBox.information(self, "Exportado", f"Glossário exportado com sucesso para: {path}")

    def _import_series(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Importar Glossário de Série", "", "Arquivos JSON (*.json)"
        )
        if path:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    imported = Glossary.from_json(f.read())
            except Exception as exc:
                QMessageBox.critical(self, "Erro", f"Não foi possível ler o arquivo: {exc}")
                return

            reply = QMessageBox.question(
                self,
                "Mesclar Glossário",
                "Deseja sobrescrever termos existentes se houver conflito? (Escolha 'Não' para manter os termos atuais)",
            )
            overwrite = reply == QMessageBox.StandardButton.Yes

            current_entries = self._collect_entries()
            cur_g = Glossary(entries=current_entries, global_rules=self.glossary.global_rules)
            cur_g.merge(imported, overwrite=overwrite)
            self.glossary = cur_g
            self._load_table()
            QMessageBox.information(self, "Mesclagem Concluída", f"Glossário mesclado com {len(self.glossary.entries)} termos totais.")

    def _save_and_close(self) -> None:
        entries = self._collect_entries()
        self.glossary.entries = entries
        save_book_glossary(self.book_hash, self.glossary)
        self.accept()


class QAInspectionDialog(QDialog):
    """Interactive QA review dialog to inspect, edit manually, or selectively retranslate flagged segments."""

    def __init__(
        self,
        problematic_segments: list[dict[str, Any]],
        chapter_labels: dict[int, str],
        cache: TranslationCache,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.problematic_segments = list(problematic_segments)
        self.chapter_labels = chapter_labels
        self.cache = cache
        self.selected_segments: list[dict[str, Any]] = []
        self.manual_edits_count: int = 0
        self._loading = False

        self.setWindowTitle(f"Inspeção de Qualidade (QA) — {len(self.problematic_segments)} segmento(s)")
        self.resize(980, 580)
        self._init_ui()
        self._populate()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        info = QLabel(
            "Revise os trechos sinalizados pelo QA. Você pode <b>editar a tradução diretamente</b> na tabela "
            "(salva automaticamente com proteção manual) ou desmarcar falsos positivos antes de retraduzir."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #cbd5e1;")
        layout.addWidget(info)

        # Summary by issue type
        self.lbl_issue_summary = QLabel("")
        self.lbl_issue_summary.setObjectName("qaSummaryLabel")
        self.lbl_issue_summary.setWordWrap(True)
        layout.addWidget(self.lbl_issue_summary)

        # Quick filter & search row
        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        filter_row.addWidget(QLabel("Filtrar:"))
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Buscar por capítulo, problema, original ou tradução...")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.textChanged.connect(self._apply_filter)
        filter_row.addWidget(self.filter_edit, 1)

        self.issue_filter_combo = QComboBox()
        self.issue_filter_combo.addItem("Todos os tipos", "")
        self.issue_filter_combo.currentIndexChanged.connect(self._apply_filter)
        filter_row.addWidget(self.issue_filter_combo)

        self.lbl_filter_count = QLabel("")
        self.lbl_filter_count.setStyleSheet("color: #94a3b8; font-size: 12px;")
        filter_row.addWidget(self.lbl_filter_count)
        layout.addLayout(filter_row)

        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels([
            "Retraduzir",
            "Capítulo",
            "Problemas Detectados",
            "Original",
            "Tradução (editável)",
        ])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(2, 220)
        self.table.setWordWrap(True)
        self.table.cellChanged.connect(self._on_cell_changed)
        layout.addWidget(self.table, 1)

        btn_row = QHBoxLayout()
        btn_all = QPushButton("Marcar Todos")
        btn_all.clicked.connect(lambda: self._set_all_checked(True))
        btn_none = QPushButton("Desmarcar Todos")
        btn_none.clicked.connect(lambda: self._set_all_checked(False))
        self.btn_approve_selected = QPushButton("✓ Aprovar / Ignorar")
        self.btn_approve_selected.setObjectName("btnInfo")
        self.btn_approve_selected.setToolTip(
            "Marca os trechos selecionados como aprovados manualmente (manual=1) para não reaparecerem no QA"
        )
        self.btn_approve_selected.clicked.connect(self._approve_selected)
        btn_row.addWidget(btn_all)
        btn_row.addWidget(btn_none)
        btn_row.addWidget(self.btn_approve_selected)
        btn_row.addStretch(1)

        self.btn_retranslate = QPushButton("Retraduzir Selecionados")
        self.btn_retranslate.setObjectName("btnWarning")
        self.btn_retranslate.clicked.connect(self._accept_selected)
        btn_close = QPushButton("Fechar")
        btn_close.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_retranslate)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)
        install_no_wheel_filters(self)

    @staticmethod
    def _issue_category(issue_text: str) -> str:
        raw = (issue_text or "").strip()
        if not raw:
            return "Outro"
        head = raw.split(":", 1)[0].strip().rstrip(".")
        return head or "Outro"

    def _populate(self) -> None:
        self._loading = True
        try:
            category_counts: dict[str, int] = {}
            self.table.setRowCount(len(self.problematic_segments))
            for r, seg in enumerate(self.problematic_segments):
                chk_item = QTableWidgetItem()
                chk_item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
                chk_item.setCheckState(Qt.CheckState.Checked)

                ch_idx = seg.get("chapter")
                ch_lbl = (
                    self.chapter_labels.get(ch_idx, f"Cap. {ch_idx + 1}")
                    if isinstance(ch_idx, int)
                    else "—"
                )
                ch_item = QTableWidgetItem(ch_lbl)
                ch_item.setFlags(ch_item.flags() & ~Qt.ItemFlag.ItemIsEditable)

                issues = list(seg.get("issues") or [])
                for iss in issues:
                    cat = self._issue_category(iss)
                    category_counts[cat] = category_counts.get(cat, 0) + 1
                iss_item = QTableWidgetItem("; ".join(issues))
                iss_item.setFlags(iss_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                iss_item.setForeground(QColor("#fbbf24"))

                src_item = QTableWidgetItem(seg.get("src") or "")
                src_item.setFlags(src_item.flags() & ~Qt.ItemFlag.ItemIsEditable)

                dst_item = QTableWidgetItem(seg.get("dst") or "")
                dst_item.setFlags(dst_item.flags() | Qt.ItemFlag.ItemIsEditable)

                self.table.setItem(r, 0, chk_item)
                self.table.setItem(r, 1, ch_item)
                self.table.setItem(r, 2, iss_item)
                self.table.setItem(r, 3, src_item)
                self.table.setItem(r, 4, dst_item)

            if category_counts:
                ordered = sorted(category_counts.items(), key=lambda kv: (-kv[1], kv[0]))
                summary_parts = [f"{cnt}× {cat}" for cat, cnt in ordered]
                self.lbl_issue_summary.setText("Resumo por tipo: " + " • ".join(summary_parts))
                self.issue_filter_combo.blockSignals(True)
                try:
                    self.issue_filter_combo.clear()
                    self.issue_filter_combo.addItem(f"Todos os tipos ({len(self.problematic_segments)})", "")
                    for cat, cnt in ordered:
                        self.issue_filter_combo.addItem(f"{cat} ({cnt})", cat)
                finally:
                    self.issue_filter_combo.blockSignals(False)
            else:
                self.lbl_issue_summary.setText("Resumo por tipo: nenhum problema detalhado.")

            self.table.resizeRowsToContents()
        finally:
            self._loading = False
        self._apply_filter()

    def _apply_filter(self) -> None:
        query = self.filter_edit.text().strip().lower()
        selected_cat = (self.issue_filter_combo.currentData() or "").strip().lower()
        visible = 0
        total = self.table.rowCount()
        for r in range(total):
            ch_txt = (self.table.item(r, 1).text() if self.table.item(r, 1) else "").lower()
            iss_txt = (self.table.item(r, 2).text() if self.table.item(r, 2) else "").lower()
            src_txt = (self.table.item(r, 3).text() if self.table.item(r, 3) else "").lower()
            dst_txt = (self.table.item(r, 4).text() if self.table.item(r, 4) else "").lower()

            cat_ok = True
            if selected_cat:
                seg_issues = self.problematic_segments[r].get("issues") or []
                cat_ok = any(self._issue_category(i).lower() == selected_cat for i in seg_issues)

            query_ok = True
            if query:
                query_ok = (
                    query in ch_txt
                    or query in iss_txt
                    or query in src_txt
                    or query in dst_txt
                )

            show = cat_ok and query_ok
            self.table.setRowHidden(r, not show)
            if show:
                visible += 1
        self.lbl_filter_count.setText(f"{visible}/{total}")

    def _set_all_checked(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for r in range(self.table.rowCount()):
            if self.table.isRowHidden(r):
                continue
            item = self.table.item(r, 0)
            if item:
                item.setCheckState(state)

    def _approve_selected(self) -> None:
        """Mark checked visible rows as manually approved (manual=1) so QA permanently ignores them."""
        self._loading = True
        try:
            for r, seg in enumerate(self.problematic_segments):
                if self.table.isRowHidden(r):
                    continue
                chk = self.table.item(r, 0)
                if not chk or chk.checkState() != Qt.CheckState.Checked:
                    continue
                cache_key = seg.get("cache_key") or ""
                dst_item = self.table.item(r, 4)
                dst_text = dst_item.text() if dst_item else (seg.get("dst") or "")
                if cache_key:
                    self.cache.set(cache_key, seg.get("src") or "", dst_text, manual=1)
                    seg["dst"] = dst_text
                    self.manual_edits_count += 1
                    chk.setCheckState(Qt.CheckState.Unchecked)
                    iss = self.table.item(r, 2)
                    if iss:
                        iss.setText("Aprovado manualmente ✓")
                        iss.setForeground(QColor("#4ade80"))
        finally:
            self._loading = False

    def _on_cell_changed(self, row: int, col: int) -> None:
        if self._loading or col != 4 or not (0 <= row < len(self.problematic_segments)):
            return
        seg = self.problematic_segments[row]
        item = self.table.item(row, 4)
        if not item:
            return
        new_text = item.text()
        cache_key = seg.get("cache_key") or ""
        if cache_key:
            self.cache.set(cache_key, seg.get("src") or "", new_text, manual=1)
            seg["dst"] = new_text
            self.manual_edits_count += 1
            chk = self.table.item(row, 0)
            if chk:
                chk.setCheckState(Qt.CheckState.Unchecked)
            iss = self.table.item(row, 2)
            if iss:
                iss.setText("Corrigido manualmente ✍️")
                iss.setForeground(QColor("#38bdf8"))

    def _accept_selected(self) -> None:
        chosen: list[dict[str, Any]] = []
        for r, seg in enumerate(self.problematic_segments):
            chk = self.table.item(r, 0)
            if chk and chk.checkState() == Qt.CheckState.Checked:
                chosen.append(seg)
        self.selected_segments = chosen
        self.accept()
