"""Dark editorial theme stylesheet, wheel-scroll guard, and formatting helpers."""

from __future__ import annotations

import html
import os
import re
from typing import Optional

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QSize, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QComboBox, QDoubleSpinBox, QLayout, QLayoutItem, QSizePolicy, QSpinBox, QWidget


def apply_dark_palette(app: Optional[QApplication]) -> None:
    """Apply a dark Fusion QPalette so native controls (checkboxes, radios, tooltips) render crisply."""
    if app is None:
        return
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor("#0b1120"))
    pal.setColor(QPalette.ColorRole.WindowText, QColor("#e2e8f0"))
    pal.setColor(QPalette.ColorRole.Base, QColor("#0b1323"))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor("#131c31"))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor("#131c31"))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor("#e2e8f0"))
    pal.setColor(QPalette.ColorRole.Text, QColor("#e2e8f0"))
    pal.setColor(QPalette.ColorRole.Button, QColor("#162238"))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor("#e2e8f0"))
    pal.setColor(QPalette.ColorRole.BrightText, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.Link, QColor("#38bdf8"))
    pal.setColor(QPalette.ColorRole.Highlight, QColor("#0ea5e9"))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#041e30"))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor("#64748b"))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor("#64748b"))
    app.setPalette(pal)

DARK_STYLESHEET = """
QMainWindow, QDialog, QWidget#scrollContent {
    background-color: #0b1120;
    color: #e2e8f0;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}
QScrollArea {
    border: none;
    background-color: #0b1120;
}
QScrollBar:vertical {
    background: #0b1120;
    width: 9px;
    margin: 2px;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #334155;
    min-height: 28px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #475569;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QScrollBar:horizontal {
    background: #0b1120;
    height: 9px;
    margin: 2px;
    border-radius: 4px;
}
QScrollBar::handle:horizontal {
    background: #334155;
    min-width: 28px;
    border-radius: 4px;
}
QScrollBar::handle:horizontal:hover {
    background: #475569;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}
QTabWidget#mainTabs::pane {
    border: none;
    border-top: 1px solid #1e2d45;
    background-color: #0b1120;
}
QTabBar::tab {
    background-color: #0f172a;
    color: #94a3b8;
    border: 1px solid #1e2d45;
    border-bottom: none;
    border-top-left-radius: 9px;
    border-top-right-radius: 9px;
    padding: 9px 18px;
    margin-right: 4px;
    font-weight: 600;
}
QTabBar::tab:hover {
    color: #e2e8f0;
    background-color: #162238;
}
QTabBar::tab:selected {
    background-color: #131c31;
    color: #38bdf8;
    border-color: #294164;
    border-bottom: 2px solid #38bdf8;
}
QFrame#headerCard {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #111b30, stop:1 #15223b);
    border: 1px solid #233554;
    border-radius: 14px;
}
QFrame#fileWarningBanner {
    background-color: #2a1c0b;
    border: 1px solid #d97706;
    border-radius: 9px;
    padding: 6px 12px;
}
QGroupBox {
    background-color: #131c31;
    border: 1px solid #22324d;
    border-radius: 12px;
    margin-top: 10px;
    padding: 14px 14px 10px 14px;
    font-weight: 600;
    color: #e2e8f0;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    padding: 0 8px;
    color: #38bdf8;
    font-size: 13px;
    font-weight: 700;
}
QLabel {
    color: #cbd5e1;
}
QLabel#titleLabel {
    font-size: 20px;
    font-weight: 700;
    color: #f8fafc;
}
QLabel#subtitleLabel {
    font-size: 12px;
    color: #94a3b8;
}
QLabel#versionBadge {
    background-color: #142847;
    border: 1px solid #0ea5e9;
    border-radius: 9px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 700;
    color: #7dd3fc;
}
QLabel.badge {
    background-color: #10192b;
    border: 1px solid #293b57;
    border-radius: 12px;
    padding: 4px 11px;
    font-size: 12px;
    font-weight: 600;
}
QFrame#dropZone {
    background-color: #0e1628;
    border: 2px dashed #334a6e;
    border-radius: 12px;
    padding: 10px 14px;
}
QFrame#dropZone:hover {
    border-color: #38bdf8;
    background-color: #122038;
}
QFrame#dropZone[dragActive="true"] {
    border-color: #22c55e;
    background-color: #122a36;
}
QFrame#advancedPanel, QFrame#ollamaPullPanel {
    background-color: #0d1526;
    border: 1px solid #1f2f4a;
    border-radius: 10px;
}
QLabel#presetSummaryLabel {
    background-color: #0c172b;
    border: 1px solid #1e3557;
    border-radius: 8px;
    padding: 7px 12px;
    color: #93c5fd;
    font-size: 12px;
    font-weight: 600;
}
QLabel#qaSummaryLabel {
    background-color: #101b30;
    border: 1px solid #243656;
    border-radius: 8px;
    padding: 6px 12px;
    color: #fde68a;
    font-size: 12px;
    font-weight: 600;
}
QPushButton[presetCard="true"] {
    background-color: #0f1a2e;
    color: #cbd5e1;
    border: 1px solid #253859;
    border-radius: 10px;
    padding: 9px 14px;
    font-size: 13px;
    font-weight: 600;
}
QPushButton[presetCard="true"]:hover:enabled {
    border-color: #38bdf8;
    background-color: #162642;
    color: #f8fafc;
}
QPushButton[presetCard="true"]:checked {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #153459, stop:1 #0f2744);
    border: 1.5px solid #38bdf8;
    color: #7dd3fc;
    font-weight: 700;
}
QPushButton[collapsibleToggle="true"] {
    background-color: #0f1a2e;
    color: #94a3b8;
    border: 1px solid #233554;
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 12px;
    font-weight: 600;
    text-align: left;
}
QPushButton[collapsibleToggle="true"]:hover:enabled {
    border-color: #38bdf8;
    background-color: #16233b;
    color: #e2e8f0;
}
QPushButton[collapsibleToggle="true"]:checked {
    background-color: #13233d;
    border-color: #2d4e7a;
    color: #7dd3fc;
}
QPushButton[readerTool="true"] {
    padding: 6px 11px;
    font-size: 12px;
}
QLineEdit, QComboBox, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox {
    background-color: #0b1323;
    color: #f1f5f9;
    border: 1px solid #273854;
    border-radius: 8px;
    padding: 6px 10px;
    selection-background-color: #0284c7;
}
QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #38bdf8;
}
QComboBox::drop-down {
    border: none;
    width: 24px;
}
QComboBox QAbstractItemView {
    background-color: #131c31;
    color: #f1f5f9;
    border: 1px solid #2d4263;
    selection-background-color: #0284c7;
    outline: 0;
}
QListWidget, QTableWidget {
    background-color: #0b1323;
    color: #e2e8f0;
    border: 1px solid #22324d;
    border-radius: 8px;
    gridline-color: #1e2d45;
}
QTableWidget::item:selected, QListWidget::item:selected {
    background-color: #1e3a5f;
    color: #f8fafc;
}
QHeaderView::section {
    background-color: #162238;
    color: #cbd5e1;
    border: none;
    border-bottom: 1px solid #293b57;
    padding: 6px 8px;
    font-weight: 600;
}
QSplitter::handle {
    background-color: #1e2d45;
    width: 3px;
}
QPushButton {
    background-color: #162238;
    color: #e2e8f0;
    border: 1px solid #2d4263;
    border-radius: 8px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton:hover:enabled {
    border-color: #38bdf8;
    background-color: #1d2d4a;
    color: #ffffff;
}
QPushButton:pressed:enabled {
    background-color: #131f35;
}
QPushButton:disabled {
    opacity: 0.45;
    color: #64748b;
}
QPushButton#btnPrimary {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #38bdf8, stop:1 #0284c7);
    color: #041e30;
    border: 1px solid #7dd3fc;
    border-radius: 9px;
    padding: 10px 22px;
    font-size: 14px;
    font-weight: 700;
}
QPushButton#btnPrimary:hover:enabled {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7dd3fc, stop:1 #38bdf8);
    color: #041e30;
}
QPushButton#btnPrimary:pressed:enabled {
    background-color: #0284c7;
    color: #f8fafc;
}
QPushButton#btnSuccess {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #22c55e, stop:1 #16a34a);
    color: #042812;
    border: none;
    font-weight: 700;
}
QPushButton#btnSuccess:hover:enabled {
    background-color: #4ade80;
    color: #042812;
}
QPushButton#btnInfo {
    background-color: #152c47;
    color: #7dd3fc;
    border: 1px solid #0284c7;
}
QPushButton#btnInfo:hover:enabled {
    background-color: #1c3b5e;
    border-color: #38bdf8;
}
QPushButton#btnCalibre {
    background-color: #142a2e;
    color: #6ee7b7;
    border: 1px solid #10b981;
}
QPushButton#btnCalibre:hover:enabled {
    background-color: #18383d;
    border-color: #34d399;
}
QPushButton#btnWarning {
    background-color: #3b260b;
    color: #fde68a;
    border: 1px solid #d97706;
}
QPushButton#btnWarning:hover:enabled {
    background-color: #543710;
}
QPushButton#btnDanger {
    background-color: #3b1518;
    color: #fca5a5;
    border: 1px solid #991b1b;
}
QPushButton#btnDanger:hover:enabled {
    background-color: #5c1c20;
}
QCheckBox, QRadioButton {
    color: #e2e8f0;
    spacing: 8px;
}
QProgressBar {
    background-color: #0b1323;
    border: 1px solid #273854;
    border-radius: 9px;
    height: 22px;
    text-align: center;
    color: #f8fafc;
    font-size: 12px;
    font-weight: 700;
}
QProgressBar::chunk {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284c7, stop:0.55 #38bdf8, stop:1 #22c55e);
    border-radius: 8px;
}
"""


def sanitize_output_stem(stem: str) -> str:
    """Clean noisy library/archive suffixes (e.g. Anna's Archive hashes) from output filenames."""
    clean = (stem or "").strip()
    if not clean:
        return "livro"
    clean = re.sub(r"\s*--\s*(?:anna[’']s archive|z-?lib(?:rary)?|libgen|oceanofpdf).*$", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\s*\((?:z-?library|anna[’']s archive)\)\s*$", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\s*--\s*[0-9a-f]{16,}\s*$", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"(?:_(?:traduzido|parcial|pt[-_]?br)|_cap\d+-\d+)+$", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"[\\/:*?\"<>|]+", " ", clean)
    clean = re.sub(r"\s*(?:--\s*){2,}", " -- ", clean)
    clean = re.sub(r"\s{2,}", " ", clean).strip(" -_.")
    if len(clean) > 80:
        truncated = clean[:80].rsplit(" ", 1)[0].strip(" -_.")
        clean = truncated if len(truncated) >= 24 else clean[:80].strip(" -_.")
    return clean or (stem.strip(" -_.") or "livro")


def resolve_clean_output_path(
    output_dir: str,
    stem: str,
    out_ext: str,
    chapter_range: Optional[tuple[int, int]] = None,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    stem = sanitize_output_stem(stem)
    suffix = f"_cap{chapter_range[0]}-{chapter_range[1]}" if chapter_range else ""
    candidate = os.path.join(output_dir, f"{stem}_traduzido{suffix}{out_ext}")
    if not os.path.exists(candidate):
        return candidate
    try:
        with open(candidate, "r+b"):
            return candidate
    except OSError:
        pass
    counter = 1
    while True:
        alt = os.path.join(output_dir, f"{stem}_traduzido{suffix}_{counter}{out_ext}")
        if not os.path.exists(alt):
            return alt
        try:
            with open(alt, "r+b"):
                return alt
        except OSError:
            counter += 1


def format_duration(seconds: float) -> str:
    secs = max(0, int(seconds))
    mins, rem = divmod(secs, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}h {mins:02d}m {rem:02d}s"
    if mins > 0:
        return f"{mins}m {rem:02d}s"
    return f"{rem}s"


def format_reader_html(text: str, is_untranslated: bool = False) -> str:
    """Safely escape text for QTextBrowser reading mode while rendering <brN/> cleanly."""
    escaped = html.escape(text or "")
    escaped = re.sub(r"&lt;br\d*\s*/?&gt;", "<br/>", escaped, flags=re.IGNORECASE)
    escaped = re.sub(r"&lt;/?t\d+&gt;", "", escaped, flags=re.IGNORECASE)
    if is_untranslated:
        return f"<span style='color: #64748b;'>{escaped}</span>"
    return escaped


class _NoWheelEventFilter(QObject):
    """Block accidental mouse-wheel value changes on closed combos and spinboxes."""

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Wheel:
            if isinstance(watched, QComboBox):
                view = watched.view()
                if view is None or not view.isVisible():
                    event.ignore()
                    return True
            elif isinstance(watched, (QSpinBox, QDoubleSpinBox)):
                event.ignore()
                return True
        return super().eventFilter(watched, event)


def install_no_wheel_filters(root: QObject) -> _NoWheelEventFilter:
    """Attach a shared wheel-guard filter to all QComboBox/QSpinBox children of root."""
    filt = getattr(root, "_no_wheel_filter", None)
    if filt is None:
        filt = _NoWheelEventFilter(root)
        setattr(root, "_no_wheel_filter", filt)
    for cls in (QComboBox, QSpinBox, QDoubleSpinBox):
        for widget in root.findChildren(cls):
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            widget.installEventFilter(filt)
    return filt


def make_combo_responsive(combo: QComboBox, min_chars: int = 6) -> QComboBox:
    """Prevent long combo items from forcing horizontal overflow while letting the combo expand."""
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(max(4, int(min_chars)))
    combo.setMinimumWidth(0)
    combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    view = combo.view()
    if view is not None:
        view.setTextElideMode(Qt.TextElideMode.ElideRight)
    return combo


class FlowLayout(QLayout):
    """Responsive wrapping layout that flows child widgets onto new rows when width is constrained."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        margin: int = 0,
        h_spacing: int = 8,
        v_spacing: int = 8,
    ) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._h_space = h_spacing
        self._v_space = v_spacing
        self.setContentsMargins(margin, margin, margin, margin)

    def __del__(self) -> None:
        while self._items:
            self.takeAt(0)

    def addItem(self, item: QLayoutItem) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> Optional[QLayoutItem]:
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> Optional[QLayoutItem]:
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize(0, 0)
        for item in self._items:
            w = item.widget()
            if w is not None and w.isHidden():
                continue
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        return size

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        margins = self.contentsMargins()
        effective = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        x = effective.x()
        y = effective.y()
        line_height = 0

        for item in self._items:
            w = item.widget()
            if w is not None and w.isHidden():
                continue
            hint = item.sizeHint()
            next_x = x + hint.width() + self._h_space
            if next_x - self._h_space > effective.right() and line_height > 0:
                x = effective.x()
                y += line_height + self._v_space
                next_x = x + hint.width() + self._h_space
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x = next_x
            line_height = max(line_height, hint.height())

        return y + line_height - rect.y() + margins.bottom()
