# -*- coding: utf-8 -*-
"""한/영 UI 전환 — 소스의 한국어 문구를 `tx('한국어 문구')` 로 감싸면 English 모드에서 `i18n_en.EN` 사전의 영어로 바뀐다.

· 언어는 프로그램 시작 때 한 번 정해진다(바꾸면 다시 시작해야 적용): 환경 변수 `XTRIB_LANG`(ko|en) →
  설정 폴더의 `lang.txt` → 기본 한국어. 설정 폴더는 `XTRIB_SETTINGS` 가 있으면 그 폴더, 없으면 `~/.x_tributary`.
· 사전에 없는 문구는 원문(한국어)을 그대로 보여 준다. 새 문구를 추가할 때는 `tx()` 로 감싸고 `i18n_en.py` 에 영어를 함께 넣는다
  (tests/test_p20_i18n.py 가 빠진 번역·감싸지 않은 한국어 문구를 잡아낸다).
· 형식 문자열은 `tx('값 %d 개') % n` 처럼 감싼 뒤에 채운다.
"""
import os

LANGS = ('ko', 'en')


def lang_file():
    base = os.path.dirname(os.environ['XTRIB_SETTINGS']) if os.environ.get('XTRIB_SETTINGS') else os.path.join(os.path.expanduser('~'), '.x_tributary')
    return os.path.join(base, 'lang.txt')


def saved_language():
    """저장된 언어(없으면 None)."""
    try:
        with open(lang_file(), encoding='utf-8') as f:
            v = f.read().strip().lower()
        return v if v in LANGS else None
    except OSError:
        return None


def save_language(lang):
    """언어를 저장한다(다음 실행부터 적용). 성공 여부."""
    if lang not in LANGS:
        return False
    try:
        os.makedirs(os.path.dirname(lang_file()), exist_ok=True)
        with open(lang_file(), 'w', encoding='utf-8') as f:
            f.write(lang)
        return True
    except OSError:
        return False


def _initial():
    v = os.environ.get('XTRIB_LANG', '').strip().lower()
    return v if v in LANGS else (saved_language() or 'ko')


_lang = _initial()
_EN = None


def language():
    return _lang


def set_language(lang):
    """현재 프로세스의 언어를 바꾼다(테스트용 — 이미 만들어진 위젯의 글자는 바뀌지 않는다)."""
    global _lang
    if lang in LANGS:
        _lang = lang


def tx(s):
    """한국어 원문 → 현재 언어의 문구."""
    global _EN
    if _lang != 'en':
        return s
    if _EN is None:
        from .i18n_en import EN
        _EN = EN
    return _EN.get(s, s)
