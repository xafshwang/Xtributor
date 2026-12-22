# -*- coding: utf-8 -*-
"""프로그램 이름·부제·감사 문구·인용 정보, About 창.

X-Tributary(X선의 지류)는 Demeter(Athena·Artemis)와 Larch 라는 큰 흐름에 합류하는 작은 물줄기라는 뜻으로, 원작자들에 대한 존경을 이름에 담았다.
"""
from qtpy import QtWidgets as W
from ..i18n import tx

APP_NAME = 'X-Tributary'
SUBTITLE = 'a companion to Demeter and Larch'
TITLE = '%s — %s' % (APP_NAME, SUBTITLE)

THANKS = (tx('X-Tributary 는 Demeter(Athena · Artemis)와 Larch 라는 큰 흐름에 합류하는 작은 지류입니다. '
          '화면 구성과 용어는 Bruce Ravel 의 Demeter(Athena · Artemis)를, 분석 엔진은 Matt Newville 의 Larch(xraylarch)를, '
          '경로 계산은 John J. Rehr 그룹의 FEFF 를 따릅니다. 원작자와 개발자 여러분께 깊이 감사드립니다.'))
THANKS_EN = ('X-Tributary is a small stream flowing into the great rivers of Demeter (Athena, Artemis) and Larch. Its layout and vocabulary '
             'follow Bruce Ravel\'s Demeter, its analysis engine is Matt Newville\'s Larch (xraylarch), and its path calculations use '
             'FEFF by the J. J. Rehr group. With deep gratitude to the original authors and developers.')
DISCLAIMER = (tx('X-Tributary 는 위 원작자들과 무관한 별개의 프로그램이며, 그들의 보증이나 검수를 받은 것이 아닙니다. '
              'Athena · Artemis · Demeter · Larch · FEFF 는 각 저작권자의 이름입니다.\n'
              'X-Tributary is an independent program, not affiliated with or endorsed by the original authors. '
              'Athena, Artemis, Demeter, Larch and FEFF are the names of their respective authors\' works.'))

COPYRIGHT = tx('저작권 · 이용: X-Tributary 에는 저작권을 주장하지 않습니다. 누구나 제한 없이 사용·복사·수정·배포할 수 있으며, 어떤 보증도 없이 있는 그대로 제공됩니다. '
               '프로그램이 쓰는 외부 구성요소(Larch · FEFF · pymatgen · Qt 등)는 각자의 라이선스를 따릅니다. '
               '이 프로그램으로 얻은 결과를 논문으로 게재할 때는 Larch 관련 문헌(아래 인용 정보의 Larch 항목)을 인용해 주세요. '
               '(경로 계산·구조 읽기에 쓴 FEFF · pymatgen, 화면 구성을 따른 Demeter 도 함께 인용하면 좋습니다.)')

CITATIONS = (
    ('Demeter / Athena / Artemis',
     'B. Ravel and M. Newville, "ATHENA, ARTEMIS, HEPHAESTUS: data analysis for X-ray absorption spectroscopy using IFEFFIT", '
     'J. Synchrotron Rad. 12, 537–541 (2005).'),
    ('Larch',
     'M. Newville, "Larch: An Analysis Package for XAFS and Related Spectroscopies", J. Phys.: Conf. Ser. 430, 012007 (2013).'),
    ('FEFF',
     'S. I. Zabinsky, J. J. Rehr, A. Ankudinov, R. C. Albers and M. J. Eller, "Multiple-scattering calculations of x-ray-absorption '
     'spectra", Phys. Rev. B 52, 2995 (1995);  J. J. Rehr and R. C. Albers, "Theoretical approaches to x-ray absorption fine structure", '
     'Rev. Mod. Phys. 72, 621 (2000).'),
    (tx('pymatgen (CIF 읽기)'),
     'S. P. Ong et al., "Python Materials Genomics (pymatgen)", Comput. Mater. Sci. 68, 314–319 (2013).'),
)
LIBRARIES = 'xraylarch · FEFF6L · pymatgen · xraydb · PySide6 (Qt) · pyqtgraph · NumPy · SciPy · scikit-learn'


def citations_text():
    return '\n\n'.join('%s\n  %s' % (a, b) for a, b in CITATIONS)


def about_text(larch_version='?'):
    """About 창과 시험에서 쓰는 순수 텍스트(HTML 이 아님)."""
    return '\n\n'.join([
        '%s\n%s' % (APP_NAME, SUBTITLE), THANKS, THANKS_EN, COPYRIGHT,
        'Acknowledgements & citations\n\n' + citations_text(),
        'Built with: %s  (xraylarch %s)' % (LIBRARIES, larch_version), DISCLAIMER])


class AboutDialog(W.QDialog):
    """About / Acknowledgements 창. 인용 정보 복사 버튼 포함."""

    def __init__(self, parent=None, larch_version='?', focus_citations=False):
        super().__init__(parent)
        self.setWindowTitle('About %s' % APP_NAME)
        self.resize(720, 640)
        lay = W.QVBoxLayout(self)
        title = W.QLabel('<span style="font-size:22px;font-weight:700">%s</span><br>'
                         '<span style="color:#6b7485">%s</span>' % (APP_NAME, SUBTITLE))
        lay.addWidget(title)
        self.browser = W.QTextBrowser()
        self.browser.setOpenExternalLinks(False)
        html = [tx('<h3>Acknowledgements · 감사</h3><p>%s</p><p>%s</p>') % (THANKS, THANKS_EN), tx('<h3 id="cite">Citations · 인용</h3><ul>')]
        html += ['<li><b>%s</b><br>%s</li>' % (a, b) for a, b in CITATIONS]
        html += ['</ul><p><b>%s</b> %s</p>' % (tx('저작권 · 이용'), COPYRIGHT.split(': ', 1)[-1]),
                 '<p><b>Built with</b> %s (xraylarch %s)</p>' % (LIBRARIES, larch_version),
                 '<hr><p style="color:#6b7485">%s</p>' % DISCLAIMER.replace('\n', '<br>')]
        self.browser.setHtml('\n'.join(html))
        lay.addWidget(self.browser, 1)
        row = W.QHBoxLayout()
        self.btn_copy = W.QPushButton('Copy citations')
        self.btn_copy.setToolTip(tx('위 인용 정보를 클립보드에 복사합니다(논문·보고서의 참고문헌에 붙여 넣기).'))
        self.btn_copy.clicked.connect(self.copy_citations)
        row.addWidget(self.btn_copy)
        row.addStretch(1)
        btn_close = W.QPushButton('Close')
        btn_close.clicked.connect(self.accept)
        row.addWidget(btn_close)
        lay.addLayout(row)
        if focus_citations:
            self.browser.scrollToAnchor('cite')

    def copy_citations(self):
        W.QApplication.clipboard().setText(citations_text())
