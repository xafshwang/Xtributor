"""모든 GUI 테스트 공통: 열 선택 대화상자(모달)는 테스트에서 띄우지 않고 제안값으로 즉시 수락한다.
대화상자 자체를 검증하는 테스트(test_p7_columns.py)는 이 패치를 우회한다(`real_dialog` 마커)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # tests/_examples.py 같은 시험용 도우미

os.environ['XTRIB_LANG'] = 'ko'                      # 시험은 한국어 화면 기준(사용자의 저장된 언어 설정에 영향받지 않게). 영어는 tests/test_p20_i18n.py 가 따로 본다


@pytest.fixture(autouse=True)
def _auto_accept_column_dialog(request, monkeypatch):
    if request.node.get_closest_marker('real_dialog'):
        return
    try:
        from qtpy import QtWidgets
        from xafs_analysis.gui.column_dialog import ColumnDialog
    except Exception:
        return
    monkeypatch.setattr(ColumnDialog, 'exec', lambda self: QtWidgets.QDialog.Accepted)


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path, monkeypatch):
    """프로그램은 보기 설정을 자동 저장·복원한다 — 시험은 사용자의 실제 설정 파일을 읽지도 쓰지도 않고 매번 빈 설정에서 시작한다."""
    monkeypatch.setenv('XTRIB_SETTINGS', str(tmp_path / 'xtrib_settings.ini'))


def pytest_configure(config):
    config.addinivalue_line('markers', 'real_dialog: 열 선택 대화상자를 자동 수락하지 않고 실제로 다룬다')



@pytest.fixture(scope='module', autouse=True)
def _close_windows_at_module_end():
    """모듈이 끝나면 그 모듈의 시험이 만든 창을 모두 닫아 지운다 — 남겨 두면 테마(앱 전체 스타일시트)를 적용할 때마다 쌓인 창 전부를 다시 그려 전체 시험이 수 시간으로 느려진다.
    (모듈 범위 fixture 가 쥔 창은 모듈이 끝난 뒤에만 지우므로 시험 도중에는 건드리지 않는다.)"""
    yield
    try:
        from qtpy import QtCore, QtWidgets
        app = QtWidgets.QApplication.instance()
        if app is not None:
            from xafs_analysis.gui.main_window import MainWindow
            for w in list(app.topLevelWidgets()):
                if isinstance(w, MainWindow):                         # 메인 창만(자식 메뉴·패널은 함께 지워진다)
                    try:
                        w.close()
                        w.deleteLater()
                    except RuntimeError:
                        pass
            app.processEvents()
            QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    except Exception:
        pass
