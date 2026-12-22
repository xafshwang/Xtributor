# -*- coding: utf-8 -*-
"""BL8C(PALADIN 데스크톱 앱) → `xafs_analysis/quality/_vendor` 로 계산 코어 6개를 바이트 그대로 복사한다.

왜 복사인가: `features.py` 는 학습과 추론이 같은 계산식을 써야 해서 한 글자도 바꾸면 안 된다.
BL8C 와 따로 배포되므로 import 대신 복사하고 SHA-256 을 기록해, 손으로 고치면 `--check` 가 알려 준다.

    python tools/sync_from_bl8c.py           # 복사 + 해시 기록, 모델(MODEL)도 quality/models 로 복사
    python tools/sync_from_bl8c.py --check   # 복사본이 BL8C 원본·기록과 같은지만 확인(종료코드 0/1)
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, 'xafs_analysis', 'quality', '_vendor')
MANIFEST = os.path.join(DEST, 'SOURCE_HASHES.json')
DEFAULT_BL8C = r'C:\xafsfit\BL8C'
FILES = [('ml/features.py', 'features.py'), ('core/xafs_engine.py', 'xafs_engine.py'),
         ('parser/raw_parser.py', 'raw_parser.py'), ('ml/edge_evidence.py', 'edge_evidence.py'),
         ('ml/model_meta.py', 'model_meta.py'), ('ml/cnn_novel.py', 'cnn_novel.py')]
MODEL = 'pipeline_v18.joblib'                     # model_store.DEFAULT_MODEL 과 같게 — 저장소에는 넣지 않고 여기서 복사한다
MODEL_DEST = os.path.join(ROOT, 'xafs_analysis', 'quality', 'models')   # cnn_novel: v17 부터 새 에너지 구역 글리치 CNN(numpy 추론)


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bl8c', default=os.environ.get('PALADIN_BL8C_DIR', DEFAULT_BL8C))
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    recorded = {}
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding='utf-8') as f:
            recorded = json.load(f).get('files', {})
    bad, out = 0, {}
    for rel, name in FILES:
        src, dst = os.path.join(a.bl8c, *rel.split('/')), os.path.join(DEST, name)
        if a.check:
            have = sha(dst) if os.path.exists(dst) else None
            want = recorded.get(name, {}).get('sha256')
            upstream = sha(src) if os.path.exists(src) else None
            ok = have is not None and have == want and (upstream is None or have == upstream)
            note = '' if ok else '  <- ' + ('복사본 없음' if have is None else '기록과 다름(수정됨?)' if have != want
                                          else 'BL8C 원본이 바뀜(동기화 필요)')
            print('%-18s %s%s' % (name, 'OK' if ok else 'DIFF', note))
            bad += 0 if ok else 1
        else:
            if not os.path.exists(src):
                print('원본 없음:', src)
                return 1
            os.makedirs(DEST, exist_ok=True)
            shutil.copyfile(src, dst)
            out[name] = {'source': rel, 'sha256': sha(dst)}
            print('copied', name)
    msrc, mdst = os.path.join(a.bl8c, 'ml', 'models', MODEL), os.path.join(MODEL_DEST, MODEL)
    if a.check:
        ok = os.path.exists(mdst) and (not os.path.exists(msrc) or sha(msrc) == sha(mdst))
        print('%-18s %s' % (MODEL, 'OK' if ok else 'DIFF  <- ' + ('모델 없음(복사 필요)' if not os.path.exists(mdst) else 'BL8C 모델과 다름')))
    else:
        with open(MANIFEST, 'w', encoding='utf-8') as f:
            json.dump({'bl8c_dir': a.bl8c, 'files': out}, f, indent=2, ensure_ascii=False)
        if os.path.exists(msrc):
            os.makedirs(MODEL_DEST, exist_ok=True)
            shutil.copyfile(msrc, mdst)
            print('copied', MODEL)
        else:
            print('모델 없음:', msrc)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
