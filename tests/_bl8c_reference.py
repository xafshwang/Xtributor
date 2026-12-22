# -*- coding: utf-8 -*-
"""BL8C 원본 구현(`ml.auto_review.run_auto_review`)으로 판정해 JSON 으로 출력한다.

별도 프로세스로 실행한다: BL8C 는 PyQt5 를 쓰고 이 프로젝트 GUI 는 PySide6 라 한 프로세스에 섞이면 충돌한다.
사용: python _bl8c_reference.py <모델.joblib> <파일> [<파일> ...]
"""
import io
import json
import os
import sys

BL8C = os.environ.get('PALADIN_BL8C_DIR', r'C:\xafsfit\BL8C')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BL8C)
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ.pop('QT_API', None)

from PyQt5.QtWidgets import QApplication  # noqa: E402
app = QApplication([])
import joblib  # noqa: E402
import ml.auto_review as ar  # noqa: E402
from xafs_analysis.quality import model_store  # noqa: E402
from xafs_analysis.quality._vendor.raw_parser import parse_beamline_data  # noqa: E402

slot = model_store.load_model(os.path.basename(sys.argv[1]))
out = {}
for p in sys.argv[2:]:
    text = open(p, 'rb').read().decode('utf-8', errors='ignore')
    data = parse_beamline_data(text)
    data['FileName'] = os.path.basename(p)
    try:
        res = ar.run_auto_review(dict(data), slot)
        out[os.path.basename(p)] = {k: res.get(k) for k in (
            'item_name', 'predicted_category', 'n_points', 'glitch_candidates', 'edge_candidates',
            'n_glitch_in_range', 'n_glitch_candidates', 'n_edge_candidates', 'bkg_status',
            'item_confidence', 'prob_test', 'prob_noisy', 'prob_bkg_anomaly')}
    except Exception as e:
        out[os.path.basename(p)] = {'error': '%s: %s' % (type(e).__name__, e)}
sys.stdout.write('@@JSON@@' + json.dumps(out, default=str))
