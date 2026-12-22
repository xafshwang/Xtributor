# -*- coding: utf-8 -*-
"""예제 데이터 도우미. 저장소의 예제는 Fe K 3개뿐이라, 다른 흡수단이 필요한 시험(병합 거부 등)은
Fe 파일의 에너지 열만 옮긴 사본을 임시 폴더에 만들어 쓴다."""
import os


def shifted_copy(src, folder, de=3700.0, name='shifted_edge.000'):
    """src(8C 원본 형식)의 Energy(eV) 열과 Energy Origin 을 de 만큼 옮긴 사본 경로."""
    out, data = [], False
    with open(src, encoding='utf-8', errors='ignore') as f:
        for line in f:
            if data and line.strip():
                cols = line.rstrip('\n').split('\t')
                cols[0] = '%.3f' % (float(cols[0]) + de)
                line = '\t'.join(cols) + '\n'
            elif line.startswith('Energy(eV)'):
                data = True
            out.append(line)
    path = os.path.join(str(folder), name)
    with open(path, 'w', encoding='utf-8') as f:
        f.writelines(out)
    return path
