# -*- coding: utf-8 -*-
"""AI(PALADIN) 판독 실행과 후보 마커 연동 — MainWindow 믹스인."""
from qtpy import QtCore, QtWidgets as W
from .quality_panel import badge_icon, category_of, tooltip


class QualityActionsMixin:
    """AI(PALADIN) 판독 실행과 후보 마커 연동.

    필요한 속성: groups, listw, quality(숨은 패널), plots, statusBar(), current(), checked_groups(), refresh_plot().
    """

    # PALADIN 데이터 품질 -------------------------------------------------
    def run_quality(self, grp, force=False, refresh=True):
        """그룹 하나를 판정해 배지·패널·마커를 갱신한다. 판정은 힌트일 뿐 데이터·파라미터를 바꾸지 않는다."""
        if grp is None:
            return
        if grp.quality is not None and not force:
            return
        from ..quality import assess
        W.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            grp.quality = assess(grp)
        except Exception as e:                           # assess 는 예외를 dict 로 접지만 방어한다
            grp.quality = {'file_name': grp.name, 'predicted_category': 'error', 'error': '%s: %s' % (type(e).__name__, e)}
        finally:
            W.QApplication.restoreOverrideCursor()
        i = self.groups.index(grp)
        it = self.listw.item(i)
        it.setIcon(badge_icon(category_of(grp.quality)))
        it.setToolTip(tooltip(grp.quality))
        if refresh and grp is self.current():
            self.quality.set_result(grp.quality)
            self.refresh_plot()
        self.statusBar().showMessage('%s: %s' % (grp.name, tooltip(grp.quality).splitlines()[0]))

    def run_quality_all(self):
        self._run_quality_many(list(self.groups))

    def run_quality_selected(self):
        sel = self.checked_groups() or [self.groups[self.listw.row(it)] for it in self.listw.selectedItems()]
        self._run_quality_many(sel or ([self.current()] if self.current() else []))

    def _run_quality_many(self, groups):
        for n, g in enumerate(groups, 1):
            self.statusBar().showMessage('AI check %d/%d: %s …' % (n, len(groups), g.name))
            W.QApplication.processEvents()
            self.run_quality(g, force=True, refresh=False)
        self.quality.set_result(self.current().quality if self.current() else None)
        self.refresh_plot()
        self.statusBar().showMessage('AI check finished for %d group(s)' % len(groups))

    def _on_markers_toggled(self, on):
        self.plots.show_markers = on
        self.refresh_plot()

    def _on_point_selected(self, energy):
        self.plots.highlight = energy
        self.refresh_plot()
