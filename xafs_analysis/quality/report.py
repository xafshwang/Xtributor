# -*- coding: utf-8 -*-
"""AI(PALADIN) 판독 결과 일괄 보고서 — CSV(엑셀용 UTF-8 BOM) 와 단독 HTML.

판독을 돌리지 않은 그룹은 '미판정'으로 남긴다(판독은 선택 기능). 결과는 참고용 힌트다.
"""
import csv
import datetime
import html
from ..i18n import tx

CATEGORY_TEXT = {'clean': tx('이상 없음'), 'glitch': tx('글리치 의심'), 'edge': tx('이종 엣지 의심'), 'bkg_anomaly': tx('배경 이상 의심'),
                 'noisy': tx('Noisy 의심'), 'test': tx('Test/미측정 의심'), 'excluded': tx('판정 대상 아님'), 'error': tx('판정 실패')}
COLOR = {'clean': '#2e9e4f', 'glitch': '#e08a00', 'edge': '#e08a00', 'bkg_anomaly': '#e08a00', 'noisy': '#d03a3a',
         'test': '#d03a3a', 'excluded': '#8a8f98', 'error': '#5b5f66', None: '#c0c4cc'}
COLUMNS = ['name', 'file', 'element', 'edge', 'e0_eV', 'edge_step', 'ai_category', 'ai_label', 'prob_test',
           'prob_noisy', 'prob_bkg_anomaly', 'n_glitch_candidates', 'glitch_energies_eV', 'n_edge_candidates',
           'edge_energies_eV', 'item', 'model', 'note']
HEADERS_KO = [tx('그룹'), tx('파일'), tx('원소'), tx('흡수단'), 'E0 (eV)', 'edge step', tx('AI 판정(코드)'), tx('AI 판정'), tx('Test 확률'),
              tx('Noisy 확률'), tx('배경 이상 확률'), tx('글리치 후보 수'), tx('글리치 후보 에너지(eV)'), tx('이종 엣지 후보 수'),
              tx('이종 엣지 후보 에너지(eV)'), 'Item', tx('모델'), tx('비고')]


def _energies(q, points_key, cand_key):
    cands = set(q.get(cand_key) or [])
    return ' '.join('%.2f' % p['energy'] for p in q.get(points_key) or [] if p['i'] in cands)


def report_rows(groups):
    rows = []
    for g in groups:
        q, r = g.quality, g.result
        row = dict.fromkeys(COLUMNS, '')
        row.update(name=g.name, file=g.filename or '(merged/imported)', element=g.element, edge=g.edge,
                   e0_eV='%.2f' % r.e0 if r is not None else '',
                   edge_step='%.4f' % r.edge_step if r is not None else '')
        if q is None:
            row.update(ai_category='', ai_label=tx('미판정'))
        else:
            cat = q.get('predicted_category')
            row.update(ai_category=cat, ai_label=CATEGORY_TEXT.get(cat, cat or ''),
                       note=q.get('exclude_reason') or q.get('error') or '')
            if 'prob_noisy' in q:
                f = lambda v: '' if v is None else '%.4f' % v
                row.update(prob_test=f(q.get('prob_test')), prob_noisy=f(q.get('prob_noisy')),
                           prob_bkg_anomaly=f(q.get('prob_bkg_anomaly')) if q.get('prob_bkg_anomaly') is not None
                           else tx('평가 안 됨'),
                           n_glitch_candidates=q.get('n_glitch_in_range', 0),
                           glitch_energies_eV=_energies(q, 'glitch_points', 'glitch_candidates'),
                           n_edge_candidates=q.get('n_edge_candidates', 0),
                           edge_energies_eV=_energies(q, 'edge_points', 'edge_candidates'),
                           item=q.get('item_name', ''))
            row['model'] = '%s (%s)' % ((q.get('model') or {}).get('file', ''), (q.get('model') or {}).get('sha256_16', ''))
        rows.append(row)
    return rows


def write_csv(groups, path):
    rows = report_rows(groups)
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:          # BOM: 엑셀에서 한글이 깨지지 않게
        w = csv.writer(f)
        w.writerow(HEADERS_KO)
        for r in rows:
            w.writerow([r[c] for c in COLUMNS])
    return path


def write_html(groups, path, title=tx('X-Tributary — AI 판독 보고서')):
    rows = report_rows(groups)
    esc = html.escape
    judged = sum(1 for r in rows if r['ai_label'] != tx('미판정'))
    cells = ['name', 'element', 'edge', 'e0_eV', 'edge_step', 'prob_test', 'prob_noisy', 'n_glitch_candidates',
             'glitch_energies_eV', 'n_edge_candidates', 'edge_energies_eV', 'note']
    heads = [tx('그룹'), tx('원소'), tx('흡수단'), 'E0', 'step', 'Test', 'Noisy', tx('글리치'), tx('글리치 에너지(eV)'), tx('이종 엣지'),
             tx('엣지 에너지(eV)'), tx('비고')]
    body = []
    for r in rows:
        cat = r['ai_category'] or None
        dot = '<span class="dot" style="background:%s"></span>' % COLOR.get(cat, COLOR[None])
        tds = ''.join('<td>%s</td>' % esc(str(r[c])) for c in cells)
        body.append('<tr><td>%s%s</td>%s</tr>' % (dot, esc(r['ai_label']), tds))
    doc = (tx('<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>%s</title><style>'
           'body{font-family:"Malgun Gothic",sans-serif;margin:24px;color:#222}table{border-collapse:collapse;font-size:13px}'
           'th,td{border:1px solid #ccc;padding:4px 8px;text-align:left}th{background:#f2f2f2}'
           '.dot{display:inline-block;width:10px;height:10px;border-radius:50%%;margin-right:6px}'
           '.note{color:#666;font-size:12px}</style></head><body><h2>%s</h2>'
           '<p class="note">생성 %s · 그룹 %d개 중 %d개 판독됨. 결과는 <b>참고용 힌트</b>이며 자동으로 확정·저장되지 않습니다.</p>'
           '<table><tr><th>AI 판정</th>%s</tr>%s</table></body></html>')) % (
        esc(title), esc(title), datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), len(rows), judged,
        ''.join('<th>%s</th>' % h for h in heads), ''.join(body))
    with open(path, 'w', encoding='utf-8') as f:
        f.write(doc)
    return path
