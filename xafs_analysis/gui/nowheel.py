# -*- coding: utf-8 -*-
"""마우스 휠로 값이 바뀌지 않게 한다.

Qt 의 콤보박스·스핀박스·슬라이더·탭 막대는 마우스 휠을 돌리면 값(선택 항목·탭)이 바뀐다. 스크롤하다가 포인터가
이런 위젯 위를 지나면 Mode·clamp·window 같은 분석 설정이 조용히 바뀌어 결과가 달라지므로 앱 전체에서 막는다.
대신 바깥 스크롤 영역이 있으면 그쪽을 스크롤해 주어 파라미터 패널의 스크롤은 그대로 동작한다.
(그래프 위의 휠 확대·축소는 화면 범위만 바꾸고 데이터 값은 바꾸지 않으므로 그대로 둔다.)
"""
from qtpy import QtCore, QtWidgets as W

BLOCKED = (W.QComboBox, W.QAbstractSpinBox, W.QSlider, W.QDial, W.QTabBar)


class NoWheelFilter(QtCore.QObject):
    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Wheel and isinstance(obj, BLOCKED):
            w = obj.parentWidget()
            while w is not None and not isinstance(w, W.QAbstractScrollArea):
                w = w.parentWidget()
            if w is not None:                                   # 값은 그대로 두고 바깥 영역만 스크롤
                bar = w.verticalScrollBar()
                dy = ev.angleDelta().y()
                if dy and bar is not None:
                    bar.setValue(bar.value() - int(dy / 120.0 * max(bar.singleStep(), 20) * 3))
            return True                                          # 위젯 자신은 휠을 받지 않는다
        return False


_FILTER = None


def install(app=None):
    """앱 전체에 한 번만 설치한다."""
    global _FILTER
    app = app or W.QApplication.instance()
    if app is not None and _FILTER is None:
        _FILTER = NoWheelFilter(app)
        app.installEventFilter(_FILTER)
    return _FILTER
