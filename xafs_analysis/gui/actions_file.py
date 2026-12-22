# -*- coding: utf-8 -*-
"""파일 열기(열 선택 창)·병합·내보내기·보고서 동작 — MainWindow 믹스인."""
import os
from qtpy import QtWidgets as W
from ..core import Params, analyze
from ..core.merge import merge_xafs
from ..io import ReadError, build_group, build_reference, read_table, suggest_specs
from ..core.project import read_project, write_project
from ..io.export import read_prj, write_columns, write_prj
from ..io.reader import _read_text as read_text
from .column_dialog import ColumnDialog
from .undo import _undoable
from ..i18n import tx


class FileActionsMixin:
    """파일 열기(열 선택 창)·병합·내보내기·보고서 동작.

    필요한 속성: groups, listw, plots, settings, act_column_dialog, act_auto_quality, statusBar(), current(), checked_groups(), run_quality().
    """

    def open_files(self):
        start = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'Examples')
        if getattr(self, 'last_dir', '') and os.path.isdir(self.last_dir):
            start = self.last_dir                                  # 마지막으로 연 폴더에서 시작
        paths, _ = W.QFileDialog.getOpenFileNames(
            self, 'Open data file(s)', start, 'All files (*);;Athena project (*.prj);;X-Tributary project (*.xtrib *.xart)')
        if paths:
            self.last_dir = os.path.dirname(str(paths[0]))
        proj = [p for p in paths if str(p).lower().endswith(('.xtrib', '.xart'))]
        for p in proj:                                              # 프로젝트 파일은 따로 처리
            self.open_project(p) if str(p).lower().endswith('.xtrib') else self.open_artemis_project(p)
        self.add_files([p for p in paths if p not in proj])

    def _register_group(self, grp):
        """분석이 끝난 그룹을 목록에 추가한다(AI 판독 전 상태). 추가된 행 번호를 돌려준다."""
        self.groups.append(grp)
        self.listw.add_group(grp)
        self._sync_rows()
        return len(self.groups) - 1

    def _load_with_dialog(self, path, n_remaining, state):
        """파일 하나 → [그룹(, 기준시료 그룹)]. 열 선택 대화상자가 켜져 있으면 확인을 받는다. 취소하면 []."""
        table = read_table(path)
        if not self.act_column_dialog.isChecked():
            return [build_group(table)]
        sig = (table.fmt, tuple(table.columns))
        spec = state.get(sig)                                        # 앞 파일에서 '나머지에도 적용'을 고른 경우
        if spec is None:
            dlg = ColumnDialog(self, table, suggest_specs(table), text=read_text(path), n_remaining=n_remaining)
            if dlg.exec() != W.QDialog.Accepted:
                self.statusBar().showMessage('Skipped %s' % os.path.basename(str(path)))
                return []
            spec = dlg.spec()
            if dlg.apply_to_rest:
                state[sig] = spec
        grp = build_group(table, spec=spec)
        ref = build_reference(grp, spec)
        return [grp] + ([ref] if ref is not None else [])

    @_undoable('Open data file(s)', groups=lambda self, paths: [], structure=True)
    def add_files(self, paths):
        last = None
        state = {}                                                   # 열 구성 → 이번 호출에서 고른 ColumnSpec
        paths = list(paths)
        for pi, p in enumerate(paths):
            try:
                if str(p).lower().endswith('.prj'):                  # Athena 프로젝트: 그룹 여러 개
                    loaded = read_prj(p)
                else:
                    loaded = self._load_with_dialog(p, len(paths) - pi - 1, state)
                for grp in loaded:
                    analyze(grp, Params())
            except (ReadError, ValueError) as e:
                W.QMessageBox.warning(self, 'Cannot read file', '%s\n\n%s' % (os.path.basename(p), e))
                continue
            except Exception as e:                      # 분석 중 예기치 못한 오류도 창을 죽이지 않는다
                W.QMessageBox.warning(self, 'Analysis error', '%s\n\n%s: %s' % (os.path.basename(p), type(e).__name__, e))
                continue
            for grp in loaded:
                last = self._register_group(grp)
                if self.act_auto_quality.isChecked():                # 선택 옵션(기본 꺼짐)
                    self.statusBar().showMessage('AI check: %s …' % grp.name)
                    W.QApplication.processEvents()
                    self.run_quality(grp, refresh=False)
        if last is not None:
            self.listw.setCurrentRow(last)
            self.statusBar().showMessage('%d group(s) loaded' % len(self.groups))

    # 병합·내보내기 ---------------------------------------------------------
    @_undoable('Merge groups', groups=lambda self, kind='mu': [], structure=True)
    def merge_selected(self, kind='mu'):
        """선택한 그룹들을 병합해 새 그룹으로 추가한다(원 그룹은 그대로)."""
        sel = self.checked_groups() or [self.groups[self.listw.row(it)] for it in self.listw.selectedItems()]
        try:
            merged = merge_xafs(sel, kind=kind, name='merge_%d' % (sum(g.fmt == 'merged' for g in self.groups) + 1))
            analyze(merged, Params())
        except Exception as e:
            W.QMessageBox.warning(self, 'Merge', str(e))
            return None
        self.listw.setCurrentRow(self._register_group(merged))
        self.statusBar().showMessage('Merged %d groups (%s) → %s' % (len(sel), 'μ(E)' if kind == 'mu' else 'norm', merged.name))
        return merged

    def _ask_save(self, title, filt, default):
        path, _ = W.QFileDialog.getSaveFileName(self, title, default, filt)
        return path

    def export_current(self, kind, path=None):
        grp = self.current()
        if grp is None or grp.result is None:
            self.statusBar().showMessage(tx('내보낼 그룹이 없습니다.'))
            return None
        ext = {'norm': 'nor', 'chi': 'chi', 'chir': 'chir'}[kind]
        path = path or self._ask_save('Save %s' % kind, '%s files (*.%s);;All files (*)' % (ext, ext),
                                      '%s.%s' % (grp.name, ext))
        if not path:
            return None
        try:
            write_columns(grp, path, kind=kind, kweight=self.plots.kweight(grp.params.kweight))
        except Exception as e:
            W.QMessageBox.warning(self, 'Save failed', '%s: %s' % (type(e).__name__, e))
            return None
        self.statusBar().showMessage('Saved %s' % path)
        return path

    def export_prj(self, path=None):
        path = path or self._ask_save('Save Athena project', 'Athena project (*.prj)', 'xafs_analysis.prj')
        if not path:
            return None
        try:
            write_prj(self.groups, path)
        except Exception as e:
            W.QMessageBox.warning(self, 'Save failed', '%s: %s' % (type(e).__name__, e))
            return None
        self.statusBar().showMessage('Saved %d group(s) to %s' % (len(self.groups), path))
        return path

    # 프로젝트: 통합(.xtrib) · Athena 단독(.prj, 위 export_prj) · Artemis 단독(.xart) ----------------
    def save_project(self, path=None, ask=False):
        """Athena(데이터 그룹)와 Artemis(모델·변수·경로 입력)를 한 파일(.xtrib)에 저장한다.
        path 도 없고 ask 도 아니면 이미 저장하거나 열어 둔 프로젝트 파일(project_path)에 바로 덮어쓴다(Ctrl+S). 처음이거나 ask=True(다른 이름으로 저장)면 대화상자를 연다."""
        path = path or (None if ask else getattr(self, 'project_path', None))
        path = path or self._ask_save('Save project (Athena + Artemis)', 'X-Tributary project (*.xtrib)',
                                      getattr(self, 'project_path', None) or 'project.xtrib')
        if not path:
            return None
        if not str(path).lower().endswith('.xtrib'):
            path = str(path) + '.xtrib'
        ui = dict(checked=self.listw.checked_rows(), current=self.listw.currentRow())
        try:
            write_project(path, groups=self.groups, artemis=self.artemis.project_state(), ui=ui)
        except Exception as e:
            W.QMessageBox.warning(self, 'Save failed', '%s: %s' % (type(e).__name__, e))
            return None
        self.project_path = str(path)
        self.statusBar().showMessage('Saved project (%d group(s), %d model(s)): %s' % (len(self.groups), len(self.artemis.models), path))
        return path

    def open_project(self, path=None):
        """통합 프로젝트(.xtrib)를 연다 — 현재 데이터 그룹과 Artemis 모델을 모두 대체한다(데이터가 있으면 먼저 묻는다)."""
        if not path:
            path, _ = W.QFileDialog.getOpenFileName(self, 'Open project', getattr(self, 'last_dir', '') or '', 'X-Tributary project (*.xtrib)')
            if not path:
                return False
        try:
            proj = read_project(path)
        except ValueError as e:
            W.QMessageBox.warning(self, 'Open project', str(e))
            return False
        if proj['kind'] != 'x-tributary-project':
            W.QMessageBox.warning(self, 'Open project', tx('Artemis 단독 파일입니다 — File ▸ Open Artemis project 로 여세요.'))
            return False
        if self.groups or self.artemis.models:
            ans = W.QMessageBox.question(self, 'Open project', tx('현재 데이터 그룹과 Artemis 모델을 모두 닫고 프로젝트를 엽니다. 계속할까요?'))
            if ans != W.QMessageBox.Yes:
                return False
        for r in reversed(range(self.listw.count())):
            self.listw.takeItem(r)
        self.groups.clear()
        self.undo_stack = type(self.undo_stack)(self.undo_stack.limit)
        for g in proj['groups']:
            try:
                analyze(g, g.params or Params())
            except Exception as e:
                W.QMessageBox.warning(self, 'Analysis error', '%s\n\n%s: %s' % (g.name, type(e).__name__, e))
                continue
            self._register_group(g)
        ui = proj['ui']
        rows = [r for r in ui.get('checked', []) if r < self.listw.count()]
        if rows:
            self.listw.set_checked_rows(rows)
        cur = int(ui.get('current', 0))
        if self.groups:
            self.listw.setCurrentRow(cur if 0 <= cur < len(self.groups) else 0)
        else:
            self._on_select(-1)
        self._sync_rows()
        self.artemis.load_project_state(proj['artemis'], replace=True)
        self.project_path = str(path)                                  # 이후 Ctrl+S 는 이 파일에 바로 저장
        self.statusBar().showMessage('Opened project: %d group(s), %d model(s) — %s' % (len(self.groups), len(self.artemis.models), path))
        return True

    def save_artemis_project(self, path=None):
        """Artemis 만(모델·변수·경로 입력·Fit 설정) 저장한다(.xart). 모델마다 CIF · feff.inp · variables.txt 를 함께 넣어 다른 도구로 가져갈 수 있다."""
        if not self.artemis.models:
            self.statusBar().showMessage(tx('저장할 Artemis 모델이 없습니다.'))
            return None
        path = path or self._ask_save('Save Artemis project', 'X-Tributary Artemis project (*.xart)', 'artemis.xart')
        if not path:
            return None
        if not str(path).lower().endswith('.xart'):
            path = str(path) + '.xart'
        try:
            write_project(path, groups=None, artemis=self.artemis.project_state(), extras=self.artemis.project_extras())
        except Exception as e:
            W.QMessageBox.warning(self, 'Save failed', '%s: %s' % (type(e).__name__, e))
            return None
        self.statusBar().showMessage('Saved Artemis project (%d model(s)): %s' % (len(self.artemis.models), path))
        return path

    def open_artemis_project(self, path=None):
        """Artemis 단독 파일(.xart)을 연다 — 모델을 현재 목록 뒤에 덧붙인다(데이터 그룹은 건드리지 않는다)."""
        if not path:
            path, _ = W.QFileDialog.getOpenFileName(self, 'Open Artemis project', getattr(self, 'last_dir', '') or '', 'X-Tributary Artemis project (*.xart)')
            if not path:
                return False
        try:
            proj = read_project(path)
        except ValueError as e:
            W.QMessageBox.warning(self, 'Open Artemis project', str(e))
            return False
        n = self.artemis.load_project_state(proj['artemis'], replace=False)
        self.statusBar().showMessage('Added %d model(s) from %s' % (n, path))
        return n > 0

    def export_report(self, fmt='csv', path=None):
        """AI 판독 보고서. 판독을 돌리지 않은 그룹은 '미판정'으로 남는다(자동으로 판독을 돌리지 않는다)."""
        from ..quality.report import write_csv, write_html
        if not self.groups:
            self.statusBar().showMessage(tx('보고서에 담을 그룹이 없습니다.'))
            return None
        path = path or self._ask_save('Save AI check report', '%s files (*.%s)' % (fmt.upper(), fmt),
                                      'ai_check_report.%s' % fmt)
        if not path:
            return None
        try:
            (write_csv if fmt == 'csv' else write_html)(self.groups, path)
        except Exception as e:
            W.QMessageBox.warning(self, 'Save failed', '%s: %s' % (type(e).__name__, e))
            return None
        n = sum(g.quality is not None for g in self.groups)
        self.statusBar().showMessage('Report saved (%d/%d groups judged): %s' % (n, len(self.groups), path))
        return path
