import os
import sys

os.environ.setdefault('QT_API', 'pyside6')

from qtpy import QtWidgets  # noqa: E402

from .gui import appicon  # noqa: E402
from .gui.main_window import MainWindow  # noqa: E402


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    app = QtWidgets.QApplication(argv)
    win = MainWindow()
    appicon.apply(app, win)
    # 기본은 도킹: 그룹·파라미터가 메인 창 왼쪽에 붙어 있고, 끌어서 옮기거나 떼어 낼 수 있다.
    # --minimal: 패널 숨김(F10), --dual: 패널을 다른 모니터의 별도 창으로(F9).
    if '--minimal' in argv:
        win.set_minimal(True)
    win.show_restored('--windowed' in argv)                              # 저장된 크기·위치로 복원(처음엔 최대화), --windowed 로 일반 창
    if '--dual' in argv:
        win.set_dual(True)
    win.add_files([a for a in argv[1:] if not a.startswith('--') and os.path.isfile(a)])
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
