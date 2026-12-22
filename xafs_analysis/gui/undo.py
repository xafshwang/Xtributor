# -*- coding: utf-8 -*-
"""실행 취소(Undo)/다시 실행(Redo) 스택. 항목은 (설명, 되돌리기 함수, 다시 하기 함수)."""
import contextlib
import copy
import functools
import numpy as np
from qtpy import QtCore
from ..core import analyze
from ..i18n import tx



class UndoStack:
    def __init__(self, limit=100):
        self.limit = limit
        self._undo = []
        self._redo = []

    def push(self, desc, undo_fn, redo_fn):
        """새 동작을 기록한다. 다시 실행 목록은 비운다."""
        self._undo.append((desc, undo_fn, redo_fn))
        if len(self._undo) > self.limit:
            del self._undo[0]
        self._redo.clear()

    def can_undo(self):
        return bool(self._undo)

    def can_redo(self):
        return bool(self._redo)

    def undo_text(self):
        return self._undo[-1][0] if self._undo else ''

    def redo_text(self):
        return self._redo[-1][0] if self._redo else ''

    def undo(self):
        """가장 최근 동작을 되돌린다. 되돌린 동작의 설명(없으면 None)."""
        if not self._undo:
            return None
        item = self._undo.pop()
        item[1]()
        self._redo.append(item)
        return item[0]

    def redo(self):
        if not self._redo:
            return None
        item = self._redo.pop()
        item[2]()
        self._undo.append(item)
        return item[0]

    def clear(self):
        self._undo.clear()
        self._redo.clear()


def _undoable(desc, groups='current', structure=False):
    """MainWindow 의 메서드를 실행 취소 가능한 동작으로 만든다. groups: 'current'(현재 그룹) 또는 (self, *인자) → 그룹 목록,
    structure: 그룹 목록(추가·삭제·순서)도 되돌릴지."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(self, *a, **k):
            if groups == 'current':
                gs = [self.current()] if self.current() is not None else []
            else:
                gs = groups(self, *a, **k)
            d = desc(self, *a, **k) if callable(desc) else desc
            st = structure(self, *a, **k) if callable(structure) else structure
            with self.undoable(d, gs, st):
                return fn(self, *a, **k)
        return wrapper
    return deco


class UndoMixin:
    """MainWindow 의 실행 취소 지원: 그룹·그룹 목록·Artemis 입력의 상태를 저장/복원한다.

    필요한 속성: undo_stack, _undo_depth, _undo_busy, groups, listw, act_undo, act_redo, artemis (MainWindow.__init__ 이 만든다).
    """

    # 실행 취소 / 다시 실행 ---------------------------------------------------------------
    @staticmethod
    def _same(a, b):
        """상태 값 비교(배열, 배열이 든 튜플·리스트 포함)."""
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return a is not None and b is not None and np.array_equal(a, b)
        if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
            return len(a) == len(b) and all(UndoMixin._same(x, y) for x, y in zip(a, b))
        return a == b

    def _gstate(self, g):
        """그룹의 되돌릴 수 있는 상태(분석 결과 result 는 빼고, 복원 뒤 다시 분석한다)."""
        cp = lambda x: None if x is None else x.copy()
        return dict(params=copy.deepcopy(g.params), eshift=g.eshift, mode=g.mode, mult=g.mult, yoff=g.yoff, frozen=g.frozen,
                    element=g.element, edge=g.edge, name=g.name, spec=copy.deepcopy(g.spec),
                    process_info=copy.deepcopy(g.process_info), energy=cp(g.energy), mu=cp(g.mu),
                    removed_e=list(g.removed_e), marked_e=list(g.marked_e), clamp_hint=g.clamp_hint,
                    pre_removal=None if g._pre_removal is None else tuple(a.copy() for a in g._pre_removal))

    def _gapply(self, g, st):
        g.params, g.eshift, g.mode, g.mult, g.yoff = copy.deepcopy(st['params']), st['eshift'], st['mode'], st['mult'], st['yoff']
        g.frozen, g.element, g.edge, g.name = st['frozen'], st['element'], st['edge'], st['name']
        g.spec, g.process_info = copy.deepcopy(st['spec']), copy.deepcopy(st['process_info'])
        g.energy = None if st['energy'] is None else st['energy'].copy()
        g.mu = None if st['mu'] is None else st['mu'].copy()
        g.removed_e, g.marked_e, g.clamp_hint = list(st['removed_e']), list(st['marked_e']), st['clamp_hint']
        g._pre_removal = None if st['pre_removal'] is None else tuple(a.copy() for a in st['pre_removal'])
        if g.energy is not None and len(g.energy) >= 20:
            try:
                analyze(g, g.params)
            except Exception as e:
                self.statusBar().showMessage(tx('%s: 되돌린 뒤 분석하지 못했습니다(%s)') % (g.name, e), 8000)

    def _struct_state(self):
        return dict(groups=list(self.groups), current=self.current(), checked=list(self.checked_groups()))

    def _struct_apply(self, st):
        """그룹 목록(추가·삭제)을 저장한 상태로 되돌리고 표를 다시 채운다."""
        self.groups[:] = st['groups']
        lw = self.listw
        lw.blockSignals(True)
        lw._filling = True
        lw.setRowCount(0)
        for g in self.groups:
            lw.add_group(g)
        for r, g in enumerate(self.groups):
            lw.item(r, 0).setCheckState(QtCore.Qt.Checked if g in st['checked'] else QtCore.Qt.Unchecked)
        lw._filling = False
        lw.blockSignals(False)
        cur = st['current']
        lw.setCurrentRow(self.groups.index(cur) if cur in self.groups else (0 if self.groups else -1))

    @contextlib.contextmanager
    def undoable(self, desc, groups=(), structure=False):
        """이 구간의 변경을 한 번의 실행 취소 단위로 기록한다. groups: 상태를 저장할 그룹들, structure: 그룹 목록 자체도 저장.
        구간 안에서 아무것도 달라지지 않았으면 기록하지 않는다. 안쪽 구간(중첩)은 바깥 구간에 합쳐진다."""
        if self._undo_depth or self._undo_busy:
            yield
            return
        groups = [g for g in groups if g is not None]
        before = [(g, self._gstate(g)) for g in groups]
        s0 = self._struct_state() if structure else None
        self._undo_depth += 1
        try:
            yield
        finally:
            self._undo_depth -= 1
            after = [(g, self._gstate(g)) for g in groups]
            s1 = self._struct_state() if structure else None
            changed = any(not all(self._same(a[1][k], b[1][k]) for k in a[1]) for a, b in zip(before, after))
            if structure:
                changed = changed or s0['groups'] != s1['groups']
            if changed:
                self.undo_stack.push(desc, lambda: self._restore(before, s0), lambda: self._restore(after, s1))
                self._update_undo_actions()

    def _restore(self, states, struct):
        self._undo_busy = True
        try:
            if struct is not None:
                self._struct_apply(struct)
            for g, st in states:
                self._gapply(g, st)
            self._sync_rows()
            self._on_select(self.listw.currentRow())
        finally:
            self._undo_busy = False

    def _push_artemis_undo(self, desc, before, after):
        if self._undo_busy:
            return
        self.undo_stack.push(desc, lambda: self._restore_pm(before), lambda: self._restore_pm(after))
        self._update_undo_actions()

    def _restore_pm(self, state):
        self._undo_busy = True
        try:
            self.artemis.restore_pm(state)
        finally:
            self._undo_busy = False

    def undo(self):
        d = self.undo_stack.undo()
        if d:
            self.statusBar().showMessage('Undo: %s' % d, 5000)
        self._update_undo_actions()
        return d

    def redo(self):
        d = self.undo_stack.redo()
        if d:
            self.statusBar().showMessage('Redo: %s' % d, 5000)
        self._update_undo_actions()
        return d

    def _update_undo_actions(self):
        st = self.undo_stack
        self.act_undo.setEnabled(st.can_undo())
        self.act_undo.setText('Undo  %s' % st.undo_text() if st.can_undo() else 'Undo')
        self.act_redo.setEnabled(st.can_redo())
        self.act_redo.setText('Redo  %s' % st.redo_text() if st.can_redo() else 'Redo')
