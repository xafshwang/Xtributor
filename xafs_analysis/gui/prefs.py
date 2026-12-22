# -*- coding: utf-8 -*-
"""프로그램 설정의 자동 저장·복원 — 따로 저장하지 않아도 다음 실행에 이어진다.

설정은 사용자 폴더의 INI 파일 하나(기본 `~/.x_tributary/settings.ini`, 환경 변수 `XTRIB_SETTINGS` 로 바꿀 수 있음)에
JSON 한 덩어리로 들어간다. 데이터(그룹·모델·경로 입력)는 저장하지 않고, 보기 설정(창·도크 비율, 그래프 설정, 테마,
Fit 설정, 3D 보기 옵션 …)만 저장한다. 읽기에 실패하거나 버전이 다르면 조용히 기본값으로 시작한다.
"""
import json
import os

from qtpy import QtCore

VERSION = 1
KEY = 'state'


def default_path():
    return os.environ.get('XTRIB_SETTINGS') or os.path.join(os.path.expanduser('~'), '.x_tributary', 'settings.ini')


class Prefs:
    def __init__(self, path=None):
        self.path = path or default_path()
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
        except OSError:
            pass
        self.q = QtCore.QSettings(self.path, QtCore.QSettings.IniFormat)
        self._last = None                                   # 마지막으로 쓴 내용(같으면 다시 쓰지 않는다)

    def load(self):
        """저장된 상태 dict(없거나 읽을 수 없으면 {})."""
        try:
            d = json.loads(str(self.q.value(KEY, '') or ''))
        except (ValueError, TypeError):
            return {}
        if not isinstance(d, dict) or d.get('version') != VERSION:
            return {}
        self._last = json.dumps(d, sort_keys=True)
        return d

    def save(self, state):
        """상태를 파일에 쓴다. 바뀐 것이 없으면 쓰지 않고 False."""
        state = dict(state, version=VERSION)
        text = json.dumps(state, sort_keys=True)
        if text == self._last:
            return False
        self.q.setValue(KEY, text)
        self.q.sync()
        self._last = text
        return True

    def clear(self):
        self.q.remove(KEY)
        self.q.sync()
        self._last = None
