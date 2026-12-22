# -*- coding: utf-8 -*-
"""3D 구조 보기 옵션 창(View ▸ 3D view options…) — Artemis 패널의 옵션 위젯을 담는 떠 있는 창."""
from qtpy import QtCore, QtWidgets as W


class View3DOptionsWindow(W.QWidget):
    """옵션 위젯(`ArtemisPanel.view_page`)을 담는 최상위 창. 닫아도 옵션 값은 그대로이고 다시 열 수 있다."""

    def __init__(self, parent, page):
        super().__init__(parent, QtCore.Qt.Window)
        self.setWindowTitle('3D view options')
        self.page = page
        lay = W.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(page)
        page.show()
        self.resize(420, 420)
        self.setMinimumWidth(360)

    def closeEvent(self, ev):
        ev.accept()
