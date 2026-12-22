"""PALADIN 데이터 품질 평가(0~3단계) — BL8C 계산 코어를 Qt·DB 없이 이식한 것.

`_vendor/` 는 BL8C 파일을 **바이트 그대로** 복사한 것이므로 손으로 고치지 말 것
(`python tools/sync_from_bl8c.py --check` 로 원본·기록과 대조한다).
"""
from .service import assess  # noqa: F401
