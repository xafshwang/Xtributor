# -*- coding: utf-8 -*-
"""앱 전체 테마(라이트 기본 / 다크) — 색 팔레트, Qt 팔레트(Fusion), 스타일시트, 그래프 색.

체크박스·라디오 같은 네이티브 위젯의 표시는 QSS 로 건드리지 않고 Fusion 스타일 + QPalette 로 맞춘다
(QSS 로 배경을 주면 체크 표시가 사라지는 문제가 있었다). QSS 는 카드·버튼·탭·입력창 테두리 등에만 쓴다.
"""
from qtpy import QtGui, QtWidgets as W

DARK = dict(
    name='dark', bg='#0d1117', panel='#141a23', card='#18202b', border='#2a3342', text='#d8dee9', muted='#8a94a6',
    accent='#2f7df6', accent_hi='#4c92ff', input='#0f141c', hover='#202a38', sel='#26446f',
    ok='#35c27a', warn='#f0a020', bad='#f05d5d', plot_bg='#0f141c', plot_fg='#aab4c4', grid_alpha=0.18,
    curves=dict(mu='#ffffff', bkg='#ff5252', pre='#5ad18f', post='#b48cf2', norm='#8ec5ff', d1='#ffb454',
                d2='#c9a27e', chi='#eef1f6', chi2='#ff6b6b', win='#4da3ff', chir_re='#4da3ff', chiq_mag='#ff6b6b'),
)
LIGHT = dict(
    name='light', bg='#e9ecf1', panel='#f4f6f9', card='#ffffff', border='#d5dae3', text='#1b2230', muted='#6b7485',
    accent='#2563eb', accent_hi='#3b7bff', input='#f6f8fb', hover='#e8eefb', sel='#d6e4ff',
    ok='#2e9e4f', warn='#d98200', bad='#d03a3a', plot_bg='#ffffff', plot_fg='#2b3340', grid_alpha=0.25,
    curves=dict(mu='#000000', bkg='#d62728', pre='#2ca02c', post='#9467bd', norm='#1f4e9c', d1='#ff7f0e',
                d2='#8c564b', chi='#000000', chi2='#d62728', win='#1f77b4', chir_re='#1f77b4', chiq_mag='#d62728'),
)
OVERLAY = ['#e6194b', '#3b7dd8', '#2e9e4f', '#f58231', '#911eb4', '#17a2b8', '#d4a000', '#c2185b', '#6d4c41', '#607d8b']
THEMES = {'dark': DARK, 'light': LIGHT}
_current = LIGHT                  # 기본은 밝은 톤(View > Theme 로 다크 전환)


def current():
    return _current


def palette(t):
    p = QtGui.QPalette()
    c = QtGui.QColor
    role = QtGui.QPalette
    for r, v in ((role.Window, t['bg']), (role.WindowText, t['text']), (role.Base, t['input']),
                 (role.AlternateBase, t['card']), (role.Text, t['text']), (role.Button, t['card']),
                 (role.ButtonText, t['text']), (role.ToolTipBase, t['card']), (role.ToolTipText, t['text']),
                 (role.Highlight, t['accent']), (role.HighlightedText, '#ffffff'), (role.PlaceholderText, t['muted']),
                 (role.Link, t['accent_hi'])):
        p.setColor(r, c(v))
    for r in (role.WindowText, role.Text, role.ButtonText):
        p.setColor(role.Disabled, r, c(t['muted']))
    return p


def stylesheet(t):
    return """
QWidget {{ font-size: 13px; }}
QMainWindow, QDialog {{ background: {bg}; }}
QToolTip {{ background: {card}; color: {text}; border: 1px solid {border}; padding: 5px 7px; }}
QMenuBar {{ background: {bg}; color: {text}; padding: 3px 8px; }}
QMenuBar::item {{ padding: 6px 11px; background: transparent; border-radius: 6px; }}
QMenuBar::item:selected {{ background: {hover}; }}
QMenu {{ background: {card}; color: {text}; border: 1px solid {border}; padding: 6px; border-radius: 8px; }}
QMenu::item {{ padding: 7px 26px 7px 16px; border-radius: 5px; }}
QMenu::item:selected {{ background: {sel}; }}
QMenu::item:disabled {{ color: {muted}; }}
QMenu::separator {{ height: 1px; background: {border}; margin: 5px 8px; }}
QStatusBar {{ background: {bg}; color: {muted}; padding: 2px 8px; }}
QToolBar#mainbar {{ background: {bg}; border: none; padding: 2px 10px 6px 10px; spacing: 6px; }}
QToolBar#mainbar QToolButton {{ background: {card}; color: {text}; border: 1px solid {border}; border-radius: 7px; padding: 6px 14px; }}
QToolBar#mainbar QToolButton:hover {{ background: {hover}; border-color: {accent}; }}
QToolBar#mainbar QToolButton:pressed {{ background: {sel}; }}
QToolBar#mainbar QToolButton:checked {{ background: {sel}; border-color: {accent}; color: {accent}; font-weight: 600; }}
QToolBar#mainbar::separator {{ width: 1px; background: {border}; margin: 4px 8px; }}
QFrame#card {{ background: {card}; border: 1px solid {border}; border-radius: 10px; }}
QWidget#dockTitle {{ background: {panel}; border-bottom: 1px solid {border}; }}
QWidget#dockTitle QLabel {{ color: {text}; font-weight: 600; }}
QWidget#dockTitle QToolButton {{ border: 1px solid transparent; border-radius: 6px; padding: 2px 8px; color: {text}; }}
QWidget#dockTitle QToolButton:hover {{ background: {hover}; border-color: {border}; }}
QFrame#header {{ background: {panel}; border: 1px solid {border}; border-radius: 10px; }}
QFrame#infoCard {{ background: {bg}; border: 1px solid {border}; border-radius: 8px; }}
QLabel {{ background: transparent; }}
QLabel#sectionTitle {{ color: {muted}; font-weight: 600; font-size: 11px; padding-top: 8px; }}
QPushButton#secbtn {{ text-align: left; background: {panel}; color: {text}; border: none; border-left: 3px solid {accent};
    border-radius: 3px; padding: 6px 10px; font-size: 11px; font-weight: 700; }}
QPushButton#secbtn:hover {{ background: {hover}; }}
QPushButton#secbtn:checked {{ background: {panel}; color: {text}; border: none; border-left: 3px solid {accent}; }}
QLabel#cardTitle {{ color: {text}; font-weight: 600; font-size: 13px; }}
QLabel#muted {{ color: {muted}; font-size: 12px; }}
QLabel#metricName {{ color: {muted}; font-size: 11px; }}
QLabel#metricValue {{ color: {text}; font-size: 17px; font-weight: 600; font-family: Consolas, 'Cascadia Mono', monospace; }}
QLabel#groupName {{ color: {text}; font-size: 15px; font-weight: 700; }}
QLabel#aiBadge {{ border-radius: 8px; font-weight: 700; font-size: 14px; padding: 6px 14px; color: #ffffff; }}
QLabel#codebox {{ font-family: Consolas, monospace; background: {input}; border: 1px solid {border}; padding: 5px; border-radius: 4px; }}
QFrame#sep {{ background: {border}; max-height: 1px; min-height: 1px; border: none; }}
QLineEdit, QComboBox, QPlainTextEdit, QTableWidget, QSpinBox, QDoubleSpinBox {{
    background: {input}; color: {text}; border: 1px solid {border}; border-radius: 6px; padding: 4px 8px;
    selection-background-color: {accent}; selection-color: #ffffff; }}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {muted}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {accent}; background: {card}; }}
QLineEdit:read-only {{ background: transparent; border: 1px solid transparent; color: {muted}; }}
QLineEdit:disabled, QComboBox:disabled {{ color: {muted}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {card}; color: {text}; border: 1px solid {border}; selection-background-color: {sel}; selection-color: {text}; }}
QListWidget {{ background: {input}; border: 1px solid {border}; border-radius: 6px; }}
QListWidget::item {{ padding: 5px 6px; border-radius: 4px; }}
QListWidget::item:selected {{ background: {sel}; color: {text}; }}
QListWidget::item:hover {{ background: {hover}; }}
QHeaderView::section {{ background: {panel}; color: {muted}; border: none; border-bottom: 1px solid {border}; padding: 5px 8px; font-weight: 600; }}
QTableWidget {{ gridline-color: {border}; alternate-background-color: {panel}; }}
QTableWidget::item {{ padding: 3px 4px; }}
QTableWidget::item:selected {{ background: {sel}; color: {text}; }}
QTableWidget::item:hover {{ background: {hover}; }}
QPushButton {{ background: {card}; color: {text}; border: 1px solid {border}; border-radius: 7px; padding: 6px 14px; }}
QPushButton:hover {{ background: {hover}; border-color: {accent}; }}
QPushButton:pressed {{ background: {sel}; }}
QPushButton:disabled {{ color: {muted}; background: {panel}; }}
QPushButton#primary {{ background: {accent}; color: #ffffff; border: none; font-weight: 600; padding: 8px 18px; }}
QPushButton#primary:hover {{ background: {accent_hi}; }}
QPushButton#primary:disabled {{ background: {border}; }}
QPushButton#seg {{ border-radius: 0px; padding: 5px 13px; margin: 0px; }}
QPushButton#seg:checked {{ background: {accent}; color: #ffffff; border-color: {accent}; }}
QPushButton#chip {{ border-radius: 13px; padding: 4px 13px; }}
QPushButton#chip:checked {{ background: {sel}; border: 1px solid {accent}; color: {text}; font-weight: 600; }}
QCheckBox, QRadioButton {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {muted}; border-radius: 4px; background: {card}; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {accent}; }}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; }}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{ border-color: {border}; }}
QRadioButton::indicator {{ width: 15px; height: 15px; border: 1px solid {muted}; border-radius: 8px; background: {card}; }}
QRadioButton::indicator:checked {{ background: {accent}; border: 4px solid {card}; outline: 1px solid {accent}; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {muted}; padding: 10px 18px; border: none; border-bottom: 3px solid transparent; font-weight: 600; }}
QTabBar::tab:hover {{ color: {text}; }}
QTabBar::tab:selected {{ color: {accent}; border-bottom: 3px solid {accent}; }}
QTabWidget::pane {{ border: 1px solid {border}; border-radius: 10px; background: {card}; top: -1px; }}
QGroupBox {{ border: 1px solid {border}; border-radius: 8px; margin-top: 12px; padding: 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {muted}; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 11px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {border}; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {muted}; }}
QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {border}; border-radius: 4px; min-width: 28px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: {border}; }}
""".format(**t)


def apply_theme(name='light', app=None):
    """앱 전체에 테마를 적용한다. 이미 만들어진 pyqtgraph 그래프는 PlotPanel.apply_theme 로 따로 갱신한다."""
    global _current
    _current = THEMES.get(name, LIGHT)
    app = app or W.QApplication.instance()
    if app is not None and app.property('xafs_theme') != _current['name']:      # 같은 테마면 다시 적용하지 않는다(느림)
        app.setStyle('Fusion')
        app.setPalette(palette(_current))
        app.setStyleSheet(stylesheet(_current))
        app.setProperty('xafs_theme', _current['name'])
    return _current
