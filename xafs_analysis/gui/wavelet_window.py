# -*- coding: utf-8 -*-
"""WT-EXAFS 창 — 현재 그룹의 k^w·χ(k) 를 Morlet 웨이블릿 변환해 k–R 지도로 보여 준다(별도 창, 중복 생성 안 함)."""
import numpy as np
import pyqtgraph as pg
from qtpy import QtCore, QtWidgets as W

from ..core.wavelet import wt_exafs
from ..i18n import tx


class WaveletWindow(W.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, QtCore.Qt.Window)
        self.setWindowTitle('WT-EXAFS')
        self.resize(760, 620)
        self.group = None
        lay = W.QVBoxLayout(self)
        bar = W.QHBoxLayout()
        lay.addLayout(bar)

        def spin(val, lo, hi, step, dec, tip):
            s = W.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setDecimals(dec)
            s.setValue(val)
            s.setToolTip(tip)
            s.setKeyboardTracking(False)
            s.valueChanged.connect(lambda *_: self.recompute())
            return s
        self.kw = spin(2, 0, 3, 1, 0, 'k-weight')
        self.kmin = spin(2, 0, 30, 0.5, 1, tx('k 표시 하한 (Å⁻¹)'))
        self.kmax = spin(12, 1, 30, 0.5, 1, tx('k 표시 상한 (Å⁻¹)'))
        self.rmin = spin(0.2, 0.05, 10, 0.1, 2, tx('R 하한 (Å)'))
        self.rmax = spin(6, 0.5, 15, 0.5, 2, tx('R 상한 (Å)'))
        self.eta = spin(10, 2, 30, 1, 1, tx('Morlet η — 크면 R 해상도↑ / k 해상도↓ (기본 10)'))
        self.sig = spin(1, 0.2, 5, 0.1, 1, tx('Morlet σ (기본 1)'))
        for lab, w in (('k-weight', self.kw), ('k', self.kmin), ('–', self.kmax), ('R', self.rmin), ('–', self.rmax),
                       ('η', self.eta), ('σ', self.sig)):
            bar.addWidget(W.QLabel(lab))
            bar.addWidget(w)
        bar.addStretch(1)
        b_img = W.QPushButton('Save image…')
        b_img.setToolTip(tx('지도(컬러바 포함)를 PNG/JPG 로 저장'))
        b_img.clicked.connect(lambda *_: self.save_image_dialog())
        b_dat = W.QPushButton('Save data…')
        b_dat.setToolTip(tx('k–R 지도 값을 텍스트(행=k, 열=R)로 저장'))
        b_dat.clicked.connect(lambda *_: self.save_data_dialog())
        bar.addWidget(b_img)
        bar.addWidget(b_dat)
        self.map = None                                  # (k, R, |W|) — 마지막으로 계산한 지도
        self.info = W.QLabel('')
        self.info.setObjectName('muted')
        lay.addWidget(self.info)

        self.glw = pg.GraphicsLayoutWidget()
        lay.addWidget(self.glw, 1)
        self.plot = self.glw.addPlot()
        self.plot.setLabel('bottom', 'k (Å⁻¹)')
        self.plot.setLabel('left', 'R (Å)')
        self.img = pg.ImageItem()
        self.plot.addItem(self.img)
        try:
            cm = pg.colormap.get('viridis')
        except Exception:
            cm = pg.colormap.get('CET-L9') if hasattr(pg.colormap, 'get') else None
        self.cmap = cm
        self.bar = pg.ColorBarItem(values=(0, 1), colorMap=cm, interactive=False) if cm is not None else None
        if self.bar is not None:
            self.bar.setImageItem(self.img, insert_in=self.plot)

    def set_group(self, grp):
        changed = grp is not self.group
        self.group = grp
        if changed and grp is not None and grp.result is not None:
            p = grp.params
            self.kw.blockSignals(True)
            self.kw.setValue(min(3, max(0, int(getattr(p, 'kweight', 2) or 2))))
            self.kw.blockSignals(False)
        self.recompute()

    def recompute(self):
        g = self.group
        self.img.clear()
        self.map = None
        if g is None or g.result is None or not hasattr(g.result, 'chi'):
            self.info.setText(tx('분석된 그룹을 선택하세요.'))
            return
        try:
            kk, R, Wm = wt_exafs(g.result.k, g.result.chi, kweight=int(self.kw.value()), kmin=self.kmin.value(),
                                 kmax=self.kmax.value(), rmin=self.rmin.value(), rmax=self.rmax.value(),
                                 nr=150, eta=self.eta.value(), sigma=self.sig.value())
        except ValueError as e:
            self.info.setText('⚠ %s' % e)
            return
        self.map = (kk, R, Wm)
        top = float(Wm.max()) or 1.0
        self.img.setImage(Wm, autoLevels=False, levels=(0, top))
        self.img.setRect(QtCore.QRectF(kk[0], R[0], kk[-1] - kk[0], R[-1] - R[0]))
        if self.bar is not None:
            self.bar.setLevels((0, top))
        self.plot.setRange(xRange=(kk[0], kk[-1]), yRange=(R[0], R[-1]), padding=0)
        i, j = np.unravel_index(np.argmax(Wm), Wm.shape)
        self.info.setText(tx('%s — 최대 |W| = %.3g  (k = %.2f Å⁻¹, R = %.2f Å)') % (g.name, top, kk[i], R[j]))

    # 저장 ---------------------------------------------------------------------------
    def _default_name(self, ext):
        return '%s_wt.%s' % ((self.group.name if self.group is not None else 'wt'), ext)

    def save_image(self, path):
        """현재 지도(축·컬러바 포함)를 이미지 파일로 저장한다."""
        if self.map is None:
            raise ValueError(tx('저장할 WT 지도가 없습니다.'))
        if not self.glw.grab().save(path):
            raise OSError(tx('이미지를 저장하지 못했습니다: %s') % path)

    def save_data(self, path):
        """지도 값을 텍스트로 저장 — 첫 행은 R(Å), 첫 열은 k(Å⁻¹), 나머지는 |W|."""
        if self.map is None:
            raise ValueError(tx('저장할 WT 지도가 없습니다.'))
        kk, R, Wm = self.map
        g = self.group
        head = ('WT-EXAFS |W(k,R)| (Morlet eta=%g sigma=%g k-weight=%d) group=%s\n'
                'first row: R (A); first column: k (1/A); first cell unused'
                % (self.eta.value(), self.sig.value(), int(self.kw.value()), g.name if g else ''))
        tab = np.zeros((len(kk) + 1, len(R) + 1))
        tab[0, 1:], tab[1:, 0], tab[1:, 1:] = R, kk, Wm
        np.savetxt(path, tab, header=head, fmt='%.6g')

    def _ask(self, title, filt, ext):
        if self.map is None:
            W.QMessageBox.warning(self, 'WT-EXAFS', tx('저장할 WT 지도가 없습니다. 분석된 그룹을 선택하세요.'))
            return None
        path, _ = W.QFileDialog.getSaveFileName(self, title, self._default_name(ext), filt)
        return path or None

    def save_image_dialog(self):
        path = self._ask('Save WT-EXAFS image', 'PNG (*.png);;JPEG (*.jpg)', 'png')
        if path:
            self._try(self.save_image, path)

    def save_data_dialog(self):
        path = self._ask('Save WT-EXAFS data', 'Text (*.dat *.txt)', 'dat')
        if path:
            self._try(self.save_data, path)

    def _try(self, fn, path):
        try:
            fn(path)
        except (OSError, ValueError) as e:
            W.QMessageBox.warning(self, 'WT-EXAFS', str(e))
