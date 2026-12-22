# -*- coding: utf-8 -*-
"""업로드된 원본 파일(바이트) → `analyze()` 입력 dict.

BL8C 의 `parser.raw_parser.parse_beamline_data` 를 그대로 쓰고(복사본), 그 위에 웹에서 필요한
검사(형식·크기)만 얹는다. 파일명에서 날짜를 추측하지 않는다 — 날짜는 판정에 쓰이지 않는다.
"""
import re

from ._vendor.raw_parser import parse_beamline_data
from .settings import MAX_FILE_BYTES
from ..i18n import tx


class ParseError(Exception):
    """사용자가 고칠 수 있는 입력 문제(형식 아님/너무 큼 등). 서버 오류가 아니다."""


def decode(raw: bytes) -> str:
    for enc in ('utf-8', 'cp949'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode('utf-8', errors='ignore')


def parse_upload(file_name: str, raw: bytes) -> dict:
    if len(raw) > MAX_FILE_BYTES:
        raise ParseError(tx("파일이 너무 큽니다(%.1f MB > %d MB).") % (len(raw) / 1e6, MAX_FILE_BYTES // 2**20))
    text = decode(raw)
    if 'Energy(eV)' not in text:
        raise ParseError(tx("PAL 8C 빔라인 원본 형식이 아닙니다('Energy(eV)' 열 머리글을 찾지 못했습니다). "
                         "이 모델은 8C 데이터로만 학습되어 다른 형식은 판정할 수 없습니다."))
    meta = parse_beamline_data(text)
    scan = meta.get('scan_data') or []
    cols = meta.get('Column Names') or []
    if not scan or len(cols) < 3:
        raise ParseError(tx("수치 데이터 영역을 읽지 못했습니다(열 %d개, 행 %d개).") % (len(cols), len(scan)))
    meta['FileName'] = file_name
    # 판정에 쓰이지 않는 큰 필드는 결과 크기를 줄이기 위해 요약만 남긴다
    return meta


_HEADER_KEEP = ('Scanning Mode', 'Energy Origin(Eo)', 'Beamline', 'Date and Time', 'Scanning Time',
                'I0', 'It & Ir', 'Sample', 'SRB')


def header_summary(meta: dict) -> dict:
    """화면에 보여 줄 헤더 요약(문자열화). 값이 없으면 생략."""
    out = {}
    for k in _HEADER_KEEP:
        if k in meta:
            out[k] = str(meta[k])[:120]
    out['n_rows'] = len(meta.get('scan_data') or [])
    out['columns'] = list(meta.get('Column Names') or [])
    return out


def eo_from_meta(meta: dict):
    m = re.search(r"([\d.]+)", str(meta.get('Energy Origin(Eo)', '')))
    try:
        return float(m.group(1)) if m else None
    except ValueError:
        return None
