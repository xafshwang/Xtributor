# -*- coding: utf-8 -*-
"""왼쪽 목록 패널: Data groups 위, Models 아래를 한 화면에 함께 보여 준다(Artemis 모드에서만 Models 가 보인다).

피팅은 '어떤 데이터'를 '어떤 모델'로 맞추는 일이라 두 목록을 동시에 볼 수 있어야 한다 — 예전에는 두 목록이 한 탭 묶음에
겹쳐 있어 오가야 했다."""
from qtpy import QtCore, QtWidgets as W
from ..i18n import tx


class SidePane(W.QWidget):
    def __init__(self, data_widget, model_widget, parent=None):
        super().__init__(parent)
        lay = W.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.split = W.QSplitter(QtCore.Qt.Vertical)
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(8)
        lay.addWidget(self.split)
        self.data_title, self.data_section = self._section('Data groups', data_widget)
        self.model_title, self.model_section = self._section('Models', model_widget)
        self.data_section.setToolTip(tx('불러온 측정 데이터. 체크한 그룹이 피팅·겹쳐 그리기의 대상입니다.'))
        self.model_section.setToolTip(tx('Artemis 모델(CIF·껍질 모델). 선택한 모델로 경로와 변수를 편집하고 피팅합니다.'))
        self.split.addWidget(self.data_section)
        self.split.addWidget(self.model_section)
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 1)
        self.model_section.hide()
        self.artemis = False

    def _section(self, title, widget):
        box = W.QWidget()
        v = W.QVBoxLayout(box)
        v.setContentsMargins(0, 6, 0, 0)
        v.setSpacing(0)
        lab = W.QLabel(title)
        lab.setObjectName('cardTitle')
        lab.setContentsMargins(10, 0, 10, 0)
        v.addWidget(lab)
        v.addWidget(widget, 1)
        return lab, box

    def set_artemis(self, on):
        """Artemis 모드: Models 목록을 Data groups 아래에 함께 보인다(높이는 반씩). Athena 모드: Data groups 만."""
        on = bool(on)
        self.artemis = on
        self.model_section.setVisible(on)
        if on:
            h = max(self.split.height(), 200)
            self.split.setSizes([h // 2, h - h // 2])

    def set_data_count(self, n):
        self.data_title.setText('Data groups (%d)' % n)

    def set_model_count(self, n):
        self.model_title.setText('Models (%d)' % n)
