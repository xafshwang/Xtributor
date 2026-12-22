# -*- coding: utf-8 -*-
"""파라미터 편집·그래프에서 지정한 E0/범위 적용·글리치 점 제거·열 지정 다시 열기 — MainWindow 믹스인."""
import copy
import numpy as np
import os
from qtpy import QtWidgets as W
from ..core import Params, analyze
from ..io import apply_spec, build_reference, spec_from_mode, suggest_specs
from ..io.reader import _read_text as read_text
from .column_dialog import ColumnDialog
from .undo import _undoable
from ..i18n import tx


class EditActionsMixin:
    """파라미터 편집·그래프에서 지정한 E0/범위 적용·글리치 점 제거·열 지정 다시 열기.

    필요한 속성: groups, listw, settings, plots, statusBar(), current(), run_quality(), refresh_plot(), _update_title(), _register_group().
    """

    # 설정값 변경 → 재계산 --------------------------------------------------
    _NUM_PARAM = {'e0': 'e0', 'pre1': 'pre1', 'pre2': 'pre2', 'norm1': 'norm1', 'norm2': 'norm2',
                  'rbkg': 'rbkg', 'bkg_kw': 'bkg_kw', 'bkg_kmin': 'bkg_kmin', 'bkg_kmax': 'bkg_kmax',
                  'kmin': 'kmin', 'kmax': 'kmax', 'dk': 'dk', 'kweight': 'kweight',
                  'rmin': 'rmin', 'rmax': 'rmax', 'dr': 'dr'}

    @staticmethod
    def _num(text):
        t = text.strip()
        return float(t) if t else None

    @_undoable(lambda self, key: 'Edit %s' % key, structure=lambda self, key: key == 'columns')
    def _on_edit(self, key):
        """한 항목이 바뀌면 그 항목만 params 에 반영하고(나머지는 자동 유지) 현재 그룹을 다시 계산한다."""
        grp = self.current()
        if grp is None:
            return
        f = self.settings.f
        if grp.frozen and key != 'freeze':
            return
        if key == 'columns':
            self._edit_columns(grp)
            return
        if key == 'freeze':
            grp.frozen = f['freeze'].isChecked()
            self.settings.set_frozen(grp.frozen)
            self.statusBar().showMessage('%s: %s' % (grp.name, 'frozen' if grp.frozen else 'unfrozen'))
            return
        old_p, old_es, old_mode = copy.deepcopy(grp.params), grp.eshift, grp.mode
        try:
            p = grp.params
            if key in self._NUM_PARAM:
                attr = self._NUM_PARAM[key]
                v = self._num(f[key].text())
                setattr(p, attr, v if v is not None else getattr(Params(), attr))
            elif key == 'e0_mode':
                code = f['e0_mode'].currentData()
                if code == 'manual':
                    p.e0 = grp.result.e0 if grp.result is not None else p.e0
                else:
                    p.e0_mode, p.e0 = code, None                 # 방식을 고르면 직접 지정을 풀고 자동 검출로
            elif key in ('clamp_lo', 'clamp_hi', 'window', 'rwindow'):
                setattr(p, key, f[key].currentText())
            elif key == 'flatten':
                p.flatten = f['flatten'].isChecked()
            elif key == 'nnorm':
                p.nnorm = next(n for n, rb in f['nnorm'].items() if rb.isChecked())
            elif key in ('step', 'fixstep'):
                v = self._num(f['step'].text())
                if key == 'step' and v is not None:
                    f['fixstep'].blockSignals(True)
                    f['fixstep'].setChecked(True)             # 값을 직접 입력하면 fix 로 간주(Athena 와 동일)
                    f['fixstep'].blockSignals(False)
                p.step = v if (f['fixstep'].isChecked() and v is not None) else None
            elif key == 'eshift':
                grp.eshift = self._num(f['eshift'].text()) or 0.0
            elif key == 'mode':
                grp.set_mode(f['mode'].currentText())
            elif key in ('mult', 'yoff'):
                grp.mult = self._num(f['mult'].text()) if self._num(f['mult'].text()) is not None else 1.0
                grp.yoff = self._num(f['yoff'].text()) or 0.0
                self.settings.show_group(grp)
                self.refresh_plot()
                return
            analyze(grp, p)
            self.statusBar().showMessage('%s: %s updated%s' % (grp.name, key, (' — ' + grp.note) if grp.note else ''))
        except Exception as e:                           # 잘못된 값/계산 실패 → 이전 상태로 되돌린다
            grp.params, grp.eshift = old_p, old_es
            if grp.mode != old_mode:
                grp.set_mode(old_mode)
            try:
                analyze(grp, grp.params)
            except Exception:
                pass
            self.statusBar().showMessage(tx('%s 를 적용하지 못했습니다 (%s: %s) — 이전 값으로 되돌렸습니다.')
                                         % (key, type(e).__name__, e), 8000)
        self._update_title(grp)
        self.settings.show_group(grp)
        self.refresh_plot()

    @_undoable(lambda self, d: 'Set ' + ', '.join(d))
    def apply_picked(self, d):
        """그래프에서 마우스로 지정한 값(E0 · pre-edge 범위 · normalization 범위)을 현재 그룹에 적용하고 다시 분석한다."""
        grp = self.current()
        if grp is None or grp.frozen:
            return
        old = copy.deepcopy(grp.params)
        try:
            for k, v in d.items():
                setattr(grp.params, k, float(v))
            analyze(grp, grp.params)
            msg = '%s: %s' % (grp.name, ', '.join('%s = %.2f' % (k, v) for k, v in d.items()))
        except Exception as e:
            grp.params = old
            try:
                analyze(grp, grp.params)
            except Exception:
                pass
            msg = tx('지정한 값을 적용하지 못했습니다(%s: %s) — 이전 값으로 되돌렸습니다.') % (type(e).__name__, e)
        self._update_title(grp)
        self.settings.show_group(grp)
        self.refresh_plot()
        self.statusBar().showMessage(msg, 8000)

    @_undoable(lambda self, action: {'remove': 'Remove glitch points', 'restore': 'Restore removed points', 'clear': 'Clear glitch marks', 'mark_candidates': 'Mark glitch candidates'}.get(action, 'Glitch ' + action))
    def glitch_action(self, action):
        """μ(E) 의 글리치 도구 — 후보 표시 · 표시한 점 제거 · 표시 지우기 · 제거한 점 복원."""
        grp = self.current()
        if grp is None or (grp.frozen and action in ('remove', 'restore')):
            return
        self.plots.canvases['E']._keep_view = True                    # 표시·제거 뒤에도 확대해 둔 범위를 유지
        if action == 'search':
            self.run_quality(grp, force=True, refresh=False)
            rows = [r for r in self.plots.canvases['E']._visible_candidates(grp) if r['type'] == 'glitch' and r['candidate']]
            self.refresh_plot()
            self.statusBar().showMessage(tx('%s: 글리치 후보 %d개를 찾았습니다%s') % (
                grp.name, len(rows), tx('(Mark candidates 로 표시 → Remove marked 로 제거)') if rows else ''), 8000)
            return
        if action == 'clear':
            grp.marked_e = []
            self.refresh_plot()
            return
        if action == 'mark_candidates':
            self.run_quality(grp, refresh=False)
            rows = [r for r in self.plots.canvases['E']._visible_candidates(grp) if r['type'] == 'glitch' and r['candidate']]
            if not rows:
                self.statusBar().showMessage(tx('%s: 표시할 글리치 후보가 없습니다.') % grp.name)
                self.refresh_plot()
                return
            e = np.asarray(grp.energy, dtype=float)
            tol = max(1.0, 2.0 * float(np.median(np.diff(e))))
            n = 0
            for r in rows:
                i = int(np.argmin(np.abs(e - r['energy'])))
                if abs(e[i] - r['energy']) <= tol and not any(abs(m - e[i]) < 1e-6 for m in grp.marked_e):
                    grp.toggle_mark(float(e[i]))
                    n += 1
            self.statusBar().showMessage(tx('%s: 글리치 후보 %d개를 표시했습니다(Remove marked 로 제거)') % (grp.name, n))
            self.refresh_plot()
            return
        old = (grp.energy.copy(), grp.mu.copy(), list(grp.removed_e), list(grp.marked_e), grp._pre_removal)
        try:
            if action == 'remove':
                if not grp.marked_e:
                    return
                n = grp.remove_points(list(grp.marked_e))
                msg = tx('%s: 글리치 %d개 점을 제거했습니다') % (grp.name, n)
            else:
                grp.restore_removed()
                msg = tx('%s: 제거했던 점을 복원했습니다') % grp.name
            analyze(grp, grp.params)
        except Exception as e:                           # 실패하면 원래 데이터로 되돌린다
            grp.energy, grp.mu, grp.removed_e, grp.marked_e, grp._pre_removal = old
            try:
                analyze(grp, grp.params)
            except Exception:
                pass
            msg = tx('글리치 %s 를 적용하지 못했습니다(%s: %s) — 원래대로 되돌렸습니다.') % (action, type(e).__name__, e)
        self._update_title(grp)
        self.settings.show_group(grp)
        self.refresh_plot()
        self.statusBar().showMessage(msg, 8000)

    def _edit_columns(self, grp):
        """현재 그룹의 열 지정을 다시 연다('Columns…'). 원본 파일에서 읽은 그룹에만 쓸 수 있다."""
        if grp.fmt in ('merged', 'athena') or not grp.filename or not os.path.isfile(grp.filename):
            self.statusBar().showMessage(tx('Columns… 는 원본 파일에서 읽은 그룹에만 쓸 수 있습니다(병합·프로젝트 그룹 제외).'))
            return
        init = grp.spec or spec_from_mode(grp, grp.mode)
        dlg = ColumnDialog(self, grp, suggest_specs(grp), text=read_text(grp.filename), initial=init)
        if dlg.exec() != W.QDialog.Accepted:
            return
        spec = dlg.spec()
        old_spec, old_mode = grp.spec, grp.mode
        try:
            apply_spec(grp, spec)                                    # 기본 조합과 같으면 이름 있는 모드로 남긴다
            analyze(grp, grp.params)
            ref = build_reference(grp, spec)
            if ref is not None:
                analyze(ref, Params())
                self._register_group(ref)
        except Exception as e:                                       # 잘못된 지정 → 이전 상태로 복구
            grp.spec = old_spec
            grp.set_mode(old_mode if old_mode != 'custom' or old_spec else 'transmission')
            try:
                analyze(grp, grp.params)
            except Exception:
                pass
            self.statusBar().showMessage(tx('열 지정을 적용하지 못했습니다(%s: %s) — 이전 설정으로 되돌렸습니다.') % (type(e).__name__, e), 8000)
        # AI 판독은 파일 원본 기준이라(PALADIN 이 자체 규칙으로 Item 을 고른다) 열 지정이 바뀌어도 유지한다
        self._update_title(grp)
        self.settings.show_group(grp)
        self.refresh_plot()
        self.statusBar().showMessage('%s: μ(E) = %s' % (grp.name, spec.expression(grp.columns)))
