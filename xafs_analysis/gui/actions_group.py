# -*- coding: utf-8 -*-
"""그룹 삭제·이름 바꾸기·파라미터 일괄 적용·초기화, 목록 우클릭 메뉴, Fit 대상 선택 — MainWindow 믹스인."""
import copy
from qtpy import QtWidgets as W
from ..core import Params, analyze
from .undo import _undoable
from ..i18n import tx


class GroupActionsMixin:
    """그룹 삭제·이름 바꾸기·파라미터 일괄 적용·초기화, 목록 우클릭 메뉴, Fit 대상 선택.

    필요한 속성: groups, listw, plots, artemis, checked_menu, statusBar(), current(), checked_groups(), _on_select(), refresh_plot().
    """

    @_undoable('Remove checked groups', groups=lambda self: [], structure=True)
    def remove_checked(self):
        rows = self.listw.checked_rows()
        if not rows:
            self.statusBar().showMessage(tx('체크한 그룹이 없습니다.'))
            return
        for r in reversed(rows):
            del self.groups[r]
            self.listw.takeItem(r)
        self._on_select(self.listw.currentRow())
        self.statusBar().showMessage('Removed %d group(s)' % len(rows))

    def _group_menu(self, pos):
        """데이터 그룹 목록 우클릭 메뉴 — 누른 행을 현재 그룹으로 삼는다."""
        row = self.listw.rowAt(pos.y())
        if not (0 <= row < len(self.groups)):
            return
        self.listw.setCurrentRow(row)
        m = self._build_group_menu()
        m.exec(self.listw.viewport().mapToGlobal(pos))

    def _build_group_menu(self):
        m = W.QMenu(self)
        m.addAction(tx('Columns…  (열 지정 · 전처리 · Rebin · Reference)'), lambda: self._on_edit('columns'))
        m.addAction('Set marked values to current', self.set_marked_to_current)
        m.addAction('Align / calibrate energy…', self.align_energy)
        m.addSeparator()
        m.addAction('Run AI check on this group', lambda: self.run_quality(self.current(), force=True))
        m.addAction('Remove this group', self.remove_current)
        m.addSeparator()
        m.addMenu(self.checked_menu)
        return m

    @_undoable('Remove group', groups=lambda self: [], structure=True)
    def remove_current(self):
        i = self.listw.currentRow()
        if 0 <= i < len(self.groups):
            del self.groups[i]
            self.listw.takeItem(i)
            self._on_select(self.listw.currentRow())

    def fit_targets(self):
        """Run fit 의 대상: Data groups 에서 체크(marked)한 그룹들 → 없으면 선택(하이라이트)한 그룹들 → 없으면 현재 그룹."""
        marked = self.checked_groups()
        if marked:
            return marked
        sel = [self.groups[r] for r in sorted({i.row() for i in self.listw.selectedIndexes()}) if 0 <= r < len(self.groups)]
        if sel:
            return sel
        g = self.current()
        return [g] if g is not None else []

    def _select_group(self, grp):
        """요약 표에서 고른 그룹을 목록에서 선택한다(그래프가 그 그룹과 피팅 곡선으로 바뀐다)."""
        if grp in self.groups:
            self.listw.setCurrentRow(self.groups.index(grp))

    @_undoable('Rename group', groups=lambda self, row, name: [self.groups[row]] if 0 <= row < len(self.groups) else [])
    def rename_group(self, row, name):
        """목록에서 이름을 더블클릭해 고친 것을 그룹에 반영한다(빈 이름이면 원래대로)."""
        if not 0 <= row < len(self.groups):
            return
        grp = self.groups[row]
        name = (name or '').strip()
        if name and name != grp.name:
            grp.name = name
            self.statusBar().showMessage(tx('이름을 "%s" 로 바꿨습니다') % name)
        self.listw.fill(row, grp)                      # 빈 이름·공백 정리까지 포함해 표를 그룹 값으로 되돌려 맞춘다
        if grp is self.current():
            self._update_title(grp)
        self.refresh_plot()

    @_undoable('Apply parameters to all groups', groups=lambda self: [g for g in self.groups if g is not self.current() and not g.frozen])
    def apply_to_all(self):
        src = self.current()
        if src is None:
            return
        n = 0
        for g in self.groups:
            if g is src or g.frozen:
                continue
            try:
                analyze(g, copy.deepcopy(src.params))
                n += 1
            except Exception as e:
                self.statusBar().showMessage('%s: %s' % (g.name, e), 8000)
        self.statusBar().showMessage('Applied to %d group(s) (frozen groups skipped)' % n)
        self.refresh_plot()

    @_undoable('Set marked values to current', groups=lambda self: [g for g in self.checked_groups() if g is not self.current() and not g.frozen])
    def set_marked_to_current(self):
        """체크(marked)한 그룹들에 현재 그룹의 분석 파라미터를 복사해 다시 계산한다(Athena 의 'Set marked values to current')."""
        src = self.current()
        if src is None:
            return
        targets = [g for g in self.checked_groups() if g is not src]
        if not targets:
            self.statusBar().showMessage(tx('체크한 그룹이 없습니다(현재 그룹 외). 목록에서 대상 그룹을 체크하세요.'))
            return
        n = skipped = 0
        for g in targets:
            if g.frozen:
                skipped += 1
                continue
            try:
                analyze(g, copy.deepcopy(src.params))
                n += 1
            except Exception as e:
                self.statusBar().showMessage('%s: %s' % (g.name, e), 8000)
        self.statusBar().showMessage(tx('%s 의 파라미터를 체크한 %d개 그룹에 적용했습니다%s') % (
            src.name, n, tx(' (frozen %d개 건너뜀)') % skipped if skipped else ''))
        self.refresh_plot()

    @_undoable('Reset group to automatic parameters')
    def reset_current(self):
        grp = self.current()
        if grp is None or grp.frozen:
            return
        grp.eshift = 0.0
        analyze(grp, Params())
        self.settings.show_group(grp)
        self.refresh_plot()

    # 에너지 정렬 · 보정 -------------------------------------------------------------------
    def align_energy(self):
        """Group ▸ Align / calibrate energy… — 체크한 그룹(없으면 현재 그룹)을 대상으로 기준시료 E0 를 맞추는 창을 연다. 적용한 그룹 수를 돌려준다."""
        from .align_dialog import AlignDialog
        base = self.checked_groups() or ([self.current()] if self.current() is not None else [])
        targets = [g for g in base if not g.frozen and g.result is not None]
        if not targets:
            self.statusBar().showMessage(tx('에너지를 맞출 분석된 그룹이 없습니다(체크하거나 선택하세요).'))
            return 0
        dlg = AlignDialog(targets, self.groups, self)
        if dlg.exec() != W.QDialog.Accepted:
            return 0
        return self.apply_energy_shifts(dlg.shifts())

    @_undoable('Align energy', groups=lambda self, shifts: list(shifts))
    def apply_energy_shifts(self, shifts):
        """{그룹: 새 eshift} 를 적용하고 다시 분석한다(frozen 은 건너뜀). 적용한 그룹 수를 돌려준다."""
        n = 0
        for g, es in shifts.items():
            if g.frozen:
                continue
            try:
                g.eshift = float(es)
                analyze(g, copy.deepcopy(g.params) if g.params is not None else Params())
                n += 1
            except Exception as e:
                self.statusBar().showMessage('%s: %s' % (g.name, e), 8000)
        cur = self.current()
        if cur is not None:
            self.settings.show_group(cur)
        self.refresh_plot()
        self.statusBar().showMessage(tx('%d개 그룹의 Energy shift 를 적용했습니다.') % n, 8000)
        return n
