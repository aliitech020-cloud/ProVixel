"""Main window."""
from __future__ import annotations

import gc
import os
import re
import sys

import numpy as np
from PySide6.QtCore import QEvent, QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QColor, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDockWidget,
    QFileDialog,
    QLabel,
    QMainWindow,
    QFrame,
    QHBoxLayout,
    QMenu,
    QMessageBox,
    QScrollArea,
    QVBoxLayout,
    QSizePolicy,
    QStackedWidget,
    QToolBar,
    QToolButton,
    QWidget,
)

from . import __version__
from .align_tool import AlignController, AlignPanel
from .cut_tool import BRUSH, ISLAND, LASSO, POLYGON, CutPanel, CutTool
from .i18n import set_language, tr
from .icons import app_icon, icon
from .mesh import MESH_EXTENSIONS, load_mesh, merge_meshes, save_mesh
from .model import MATERIALS, Model
from .models_panel import ModelsPanel, ViewBar
from .builder_tool import BuilderPanel
from .cases import Case, CaseError, CaseInfo, ModelState, default_root, mesh_hash
from .orient_tool import OrientController, OrientPanel
from .repair_tool import RepairPanel, SculptTool
from .section_tool import SectionController, SectionPanel
from .survey_tool import SurveyController, SurveyPanel
from .viewer import Viewer

UNDO_LIMIT = 30

class MainWindow(QMainWindow):
    def __init__(self, settings: QSettings):
        super().__init__()
        self.settings = settings
        self.setWindowTitle(tr("app_title"))
        self.setWindowIcon(app_icon())
        self.resize(1400, 880)
        self.setAcceptDrops(True)
        self.undo_stack: list[tuple[Model, object, np.ndarray]] = []
        self._last_dir = settings.value("last_dir", "")

        self.viewer = Viewer(self)
        self.setCentralWidget(self.viewer)

        self.cut = CutTool(self.viewer, self.active_model, self.push_undo, self._tools_changed,
                           push_selection_undo=lambda m: self.push_selection_undo(m))
        self.section = SectionController(self.viewer, lambda: self._section_changed())
        self.sculpt = SculptTool(self.viewer, self.active_model, self.push_undo, lambda: self._sculpt_changed())
        self.survey = SurveyController(self.viewer, lambda: self._selected_models(),
                                       lambda: self._survey_changed())
        self.orient = OrientController(self.viewer, self.active_model, self.push_undo,
                                       lambda: self._orient_changed())
        self.align = AlignController(self.viewer, self.push_undo, self._tools_changed, self.statusBar().showMessage)

        self.panel = ModelsPanel(self, self.viewer, self._models_changed, self.merge_models,
                                 self._remove_model, self._model_selected)
        self.model_list = self.panel.list
        self.viewer.on_middle_click = lambda x, y, ctrl, shift: self._middle_click(x, y, ctrl, shift)
        self._build_tools_dock()
        self._build_actions()
        self._build_shortcuts()
        self.statusBar().showMessage(tr("drop_hint"))
        # ---- cases
        self.case: Case | None = None
        self._case_label = None  # label of the step being edited (None = only update the last step)
        self._case_timer = QTimer(self)
        self._case_timer.setSingleShot(True)
        self._case_timer.timeout.connect(lambda: self._case_flush())
        self._update_case_ui()

    # ================================================================ UI
    def _build_tools_dock(self):
        self.tools_dock = QDockWidget(tr("cut_title"), self)
        self.tools_dock.setObjectName("tools")
        self.tools_dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.stack = QStackedWidget()
        self.cut_panel = CutPanel(self.cut)  # shown inside the Repair tab
        self.align_panel = AlignPanel(self.align, lambda: list(self.viewer.models))
        self.stack.addWidget(_scrolled(self.align_panel))
        self.section_panel = SectionPanel(self.section, lambda: list(self.viewer.models))
        self.stack.addWidget(_scrolled(self.section_panel))
        self.orient_panel = OrientPanel(self.orient)
        self.stack.addWidget(_scrolled(self.orient_panel))
        self.repair_panel = RepairPanel(self.sculpt, self.cut, self.cut_panel, lambda: self._selected_models(),
                                        self.push_undo,
                                        lambda: self._tools_changed(),
                                        lambda text: self.statusBar().showMessage(text), settings=self.settings)
        self.stack.addWidget(_scrolled(self.repair_panel))
        self.survey_panel = SurveyPanel(self.survey)
        self.stack.addWidget(_scrolled(self.survey_panel))
        from .implant_tool import ImplantPanel

        self.implant_panel = ImplantPanel(self.viewer, lambda text: self.statusBar().showMessage(text),
                                          settings=self.settings)
        self.stack.addWidget(_scrolled(self.implant_panel))
        from .inspect_tool import InspectPanel

        self.inspect_panel = InspectPanel(self.viewer, lambda: self._selected_models(), self.push_undo,
                                          lambda: self._tools_changed(),
                                          lambda text: self.statusBar().showMessage(text), self.push_selection_undo)
        self.stack.addWidget(_scrolled(self.inspect_panel))
        from .angle_tool import AnglePanel

        self.angle_panel = AnglePanel(self.viewer, lambda text: self.statusBar().showMessage(text))
        self.stack.addWidget(_scrolled(self.angle_panel))
        self.builder_panel = BuilderPanel(lambda: self._selected_models(),
                                          lambda src, mesh, part, first: self._add_built(src, mesh, part, first),
                                          lambda text: self.statusBar().showMessage(text),
                                          self.push_undo, lambda: self._tools_changed(),
                                          viewer=self.viewer, settings=self.settings)
        self.stack.addWidget(_scrolled(self.builder_panel))
        self.tools_dock.setWidget(self.stack)
        self.tools_dock.setMinimumWidth(300)
        self.addDockWidget(Qt.RightDockWidgetArea, self.tools_dock)
        self.tools_dock.hide()
        self.tools_dock.visibilityChanged.connect(lambda _: QTimer.singleShot(0, self._follow_panel))

    def _act(self, text, slot, shortcut=None, checkable=False, icon_name=None):
        a = QAction(text, self)
        if icon_name:
            a.setIcon(icon(icon_name))
        tip = text.replace("...", "")
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
            # also when the floating models panel (a separate window) has focus
            a.setShortcutContext(Qt.ApplicationShortcut)
            tip += f"  ({QKeySequence(shortcut).toString(QKeySequence.NativeText)})"
        a.setToolTip(tip)
        a.setCheckable(checkable)
        if checkable:
            a.toggled.connect(lambda on: slot(on))
        else:
            a.triggered.connect(lambda _=False: slot())
        return a

    def _build_actions(self):
        mb = self.menuBar()
        a_open = self._act(tr("open"), self.open_dialog, QKeySequence.Open, icon_name="open")
        a_save = self._act(tr("save"), self.save_model, QKeySequence.Save, icon_name="save")
        a_export = self._act(tr("save_merged"), self.save_merged)
        a_exit = self._act(tr("exit"), self.close)
        m = mb.addMenu(tr("menu_file"))
        for a in (a_open, a_save, a_export):
            m.addAction(a)
        m.addSeparator()
        m.addAction(a_exit)

        mc = mb.addMenu("&Case")
        self.a_case_new = self._act("New case...", lambda: self.new_case())
        self.a_case_open = self._act("Open case...", lambda: self.open_case())
        self.a_case_save_as = self._act("Save as case...", lambda: self.new_case(from_scene=True))
        self.a_case_save_as.setToolTip("Keep the models that are open now as a new case")
        self.a_case_info = self._act("Case information...", lambda: self.edit_case_info())
        self.a_case_history = self._act("History (saved steps)...", lambda: self.case_history(), "Ctrl+H")
        self.a_case_folder = self._act("Open case folder", lambda: self.open_case_folder())
        self.a_case_close = self._act("Close case", lambda: self.close_case())
        self.a_case_root = self._act("Cases folder...", lambda: self.choose_cases_folder())
        for a in (self.a_case_new, self.a_case_open, self.a_case_save_as, None, self.a_case_info,
                  self.a_case_history, self.a_case_folder, self.a_case_close, None, self.a_case_root):
            if a is None:
                mc.addSeparator()
            else:
                mc.addAction(a)

        a_undo = self._act(tr("undo"), self.undo, QKeySequence.Undo, icon_name="undo")
        mb.addMenu(tr("menu_edit")).addAction(a_undo)

        mv = mb.addMenu(tr("menu_view"))
        a_fit = self._act(tr("reset_view"), self.viewer.fit, "F", icon_name="fit")
        mv.addAction(a_fit)
        for key, name in (("1", "front"), ("2", "back"), ("3", "left"), ("4", "right"),
                          ("5", "top"), ("6", "bottom"), ("0", "iso")):
            mv.addAction(self._act(tr("view_" + name), lambda n=name: self.viewer.set_view(n), key,
                                   icon_name="view_" + name if name != "iso" else None))
        mv.addSeparator()
        self.a_edges = self._act(tr("wireframe"), self._toggle_edges, "E", checkable=True, icon_name="edges")
        mv.addAction(self.a_edges)
        self.a_colors = self._act(tr("scan_colors"), self._toggle_scan_colors, "C", checkable=True,
                                  icon_name="scan_colors")
        self.a_colors.setChecked(True)
        mv.addAction(self.a_colors)
        self.a_flat = self._act(tr("flat_view"), self._toggle_flat, "H", checkable=True, icon_name="flat")
        mv.addAction(self.a_flat)
        self.a_parallel = self._act(tr("parallel"), self._toggle_parallel, checkable=True)
        self.a_parallel.setChecked(str(self.settings.value("parallel_view", "true")).lower() == "true")
        self.viewer.set_parallel(self.a_parallel.isChecked())
        mv.addAction(self.a_parallel)

        self.a_cut = self._act(tr("tool_cut"), lambda: self.open_repair("cut"), "X", icon_name="cut")
        self.a_align = self._act(tr("tool_align"), self._toggle_align, "A", checkable=True, icon_name="align")
        a_merge = self._act(tr("merge"), self.merge_models, "M", icon_name="merge")
        self.a_orient = self._act(tr("tool_orient"), self._toggle_orient, "O", checkable=True, icon_name="orient")
        self.a_builder = self._act(tr("tool_builder"), self._toggle_builder, checkable=True, icon_name="builder")
        self.a_repair = self._act(tr("tool_repair"), self._toggle_repair, "R", checkable=True, icon_name="repair")
        self.a_survey = self._act(tr("tool_survey"), self._toggle_survey, "U", checkable=True, icon_name="survey")
        self.a_implant = self._act("Implant: find the system, suggest an abutment", self._toggle_implant, "I",
                                   checkable=True, icon_name="implant")
        self.a_inspect = self._act("Inspect: find holes and mesh errors", self._toggle_inspect, "N",
                                   checkable=True, icon_name="inspect")
        self.a_angle = self._act("Angle: scan body direction and angle from the view", self._toggle_angle, "G",
                                 checkable=True, icon_name="angle")
        self.a_section = self._act(tr("tool_section"), self._toggle_section, "S", checkable=True,
                                   icon_name="section")
        grp = QActionGroup(self)
        grp.setExclusionPolicy(QActionGroup.ExclusionPolicy.ExclusiveOptional)
        grp.addAction(self.a_align)
        grp.addAction(self.a_section)
        grp.addAction(self.a_orient)
        grp.addAction(self.a_builder)
        grp.addAction(self.a_survey)
        grp.addAction(self.a_repair)
        grp.addAction(self.a_implant)
        grp.addAction(self.a_inspect)
        grp.addAction(self.a_angle)
        mt = mb.addMenu(tr("menu_tools"))
        for a in (self.a_cut, self.a_align, self.a_section, self.a_orient, self.a_repair, self.a_builder, self.a_survey,
                  self.a_implant, self.a_inspect, self.a_angle, a_merge):
            mt.addAction(a)

        a_help = self._act(tr("shortcuts"), lambda: QMessageBox.information(self, tr("shortcuts"), tr("shortcut_text")),
                           icon_name="help")
        mh = mb.addMenu(tr("menu_help"))
        mh.addAction(a_help)
        mh.addAction(self._act(tr("about"), self._about))

        # top bar: case + file actions | tool groups | save state, help, settings
        tb = QToolBar("actions")
        tb.setObjectName("actionBar")
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.setIconSize(QSize(22, 22))
        self.addToolBar(Qt.TopToolBarArea, tb)
        self.case_btn = QToolButton()
        self.case_btn.setObjectName("caseButton")
        self.case_btn.setIcon(icon("case"))
        self.case_btn.setIconSize(QSize(22, 22))
        self.case_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.case_btn.setPopupMode(QToolButton.InstantPopup)
        self.case_btn.setMenu(mc)
        self.case_btn.setMinimumWidth(190)
        self.case_btn.setMaximumWidth(280)
        tb.addWidget(self.case_btn)
        gap = QWidget()
        gap.setFixedWidth(8)
        tb.addWidget(gap)
        self.a_history_tb = self._act("History", lambda: self.case_history(), icon_name="history")
        self.a_history_tb.setToolTip("History: the saved steps of the case (Ctrl+H)")
        for a in (a_open, a_save, a_undo, self.a_history_tb):
            tb.addAction(a)
        tb.addWidget(self._spacer())
        groups = [
            ("PREPARE", [(self.a_align, tr("tile_align")), (self.a_orient, tr("tile_orient")),
                         (a_merge, tr("tile_merge"))]),
            ("EDIT", [(self.a_repair, tr("tile_repair"))]),
            ("ANALYZE", [(self.a_inspect, "Inspect"), (self.a_section, tr("tile_section")),
                         (self.a_survey, tr("tile_survey")), (self.a_implant, "Implant"),
                         (self.a_angle, "Angle")]),
            ("PRODUCE", [(self.a_builder, tr("tile_builder"))]),
        ]
        # view switches float under the navigation cube
        self.view_bar = ViewBar(self, self.viewer, [self.a_colors, self.a_flat, self.a_edges, a_fit])
        for gi, (caption, tiles) in enumerate(groups):
            if gi:
                sep = QFrame()
                sep.setProperty("groupSep", True)
                sep.setFixedSize(1, 52)
                tb.addWidget(sep)
            box = QWidget()
            v = QVBoxLayout(box)
            v.setContentsMargins(4, 0, 4, 0)
            v.setSpacing(2)
            lbl = QLabel(caption)
            lbl.setProperty("groupCaption", True)
            lbl.setAlignment(Qt.AlignCenter)
            v.addWidget(lbl)
            row = QHBoxLayout()
            row.setSpacing(4)
            for a, label in tiles:
                btn = QToolButton()
                btn.setDefaultAction(a)
                btn.setText(label)
                btn.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
                btn.setIconSize(QSize(26, 26))
                btn.setProperty("tile", True)
                a.changed.connect(lambda b=btn, t=label: b.setText(t))
                row.addWidget(btn)
            v.addLayout(row)
            tb.addWidget(box)
        tb.addWidget(self._spacer())
        self.save_lbl = QLabel("")
        self.save_lbl.setObjectName("savePill")
        self.save_lbl.setFixedHeight(24)
        tb.addWidget(self.save_lbl)
        gap = QWidget()
        gap.setFixedWidth(6)
        tb.addWidget(gap)
        tb.addAction(a_help)
        settings_btn = QToolButton()
        settings_btn.setIcon(icon("settings"))
        settings_btn.setToolTip("Settings")
        settings_btn.setPopupMode(QToolButton.InstantPopup)
        sm = QMenu(settings_btn)
        sm.addAction(self.a_case_root)
        sm.addAction(self._act(tr("about"), self._about))
        settings_btn.setMenu(sm)
        tb.addWidget(settings_btn)

    @staticmethod
    def _spacer():
        w = QWidget()
        w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        return w

    def _about(self):
        box = QMessageBox(self)
        box.setWindowTitle(tr("about"))
        box.setIconPixmap(app_icon().pixmap(96, 96))
        box.setText(tr("about_text", v=__version__))
        box.exec()

    def _build_shortcuts(self):
        def sc(key, fn):
            s = QShortcut(QKeySequence(key), self)
            s.setContext(Qt.ApplicationShortcut)
            s.activated.connect(lambda: fn())

        sc(Qt.Key_Delete, self._key_delete)
        sc(Qt.Key_Escape, self._key_escape)
        sc(Qt.Key_Return, self._key_enter)
        sc(Qt.Key_Enter, self._key_enter)
        sc(Qt.Key_Backspace, self._key_backspace)
        sc("B", lambda: self._cut_mode(BRUSH))
        sc("L", lambda: self._cut_mode(LASSO))
        sc("P", lambda: self._cut_mode(POLYGON))
        sc("I", lambda: self._cut_mode(ISLAND))
        sc("[", lambda: self._brush_size(1 / 1.2))
        sc("]", lambda: self._brush_size(1.2))

    # ============================================== floating panel tracking
    # These events can arrive while __init__ is still running (Windows sends a move
    # event when the 3D view's native window is created), before the panel exists.
    def _floating(self):
        return [w for w in (getattr(self, "panel", None), getattr(self, "view_bar", None)) if w is not None]

    def _follow_panel(self):
        for w in self._floating():
            w.follow()

    def showEvent(self, ev):
        super().showEvent(ev)
        QTimer.singleShot(0, self._show_panel)

    def _show_panel(self):
        for w in self._floating():
            w.show()
            w.follow()

    def moveEvent(self, ev):
        super().moveEvent(ev)
        self._follow_panel()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        QTimer.singleShot(0, self._follow_panel)

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() == QEvent.WindowStateChange:
            if self.isMinimized():
                for w in self._floating():
                    w.hide()
            else:
                QTimer.singleShot(0, self._show_panel)

    # ============================================================ models
    def active_model(self) -> Model | None:
        row = self.model_list.currentRow()
        if 0 <= row < len(self.viewer.models):
            return self.viewer.models[row]
        if len(self.viewer.models) == 1:
            return self.viewer.models[0]
        return None

    def open_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(self, tr("open"), self._last_dir, tr("mesh_filter"))
        self.open_files(paths)

    def open_files(self, paths):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for p in paths:
                try:
                    mesh = load_mesh(p)
                except Exception as exc:  # noqa: BLE001
                    QApplication.restoreOverrideCursor()
                    QMessageBox.warning(self, tr("error"), tr("load_failed", path=p, err=exc))
                    QApplication.setOverrideCursor(Qt.WaitCursor)
                    continue
                name = os.path.splitext(os.path.basename(p))[0]
                model = Model(name, mesh, path=os.path.abspath(p))
                model.source_hash = mesh_hash(mesh)  # unchanged models only keep the file's location
                self._add_model(model)
                self._case_touch("Import")
                self._last_dir = os.path.dirname(p)
                self.settings.setValue("last_dir", self._last_dir)
                self.statusBar().showMessage(tr("loaded", name=name, faces=mesh.n_faces))
        finally:
            QApplication.restoreOverrideCursor()
        self._models_changed()

    def _add_model(self, model: Model):
        model.set_edges(self.a_edges.isChecked())
        model.set_show_colors(self.a_colors.isChecked())
        model.set_flat(self.a_flat.isChecked())
        self.viewer.add_model(model, fit=True)
        self.panel.add_model(model)

    def merge_models(self, fuse=None, gap=None):
        """Combine the selected models (or all visible ones) into one new model.

        fuse=None asks how (combine only, or fuse into one connected surface)."""
        parts = [self.viewer.models[r] for r in self.panel.selected_rows()]
        if len(parts) < 2:
            parts = [m for m in self.viewer.models if m.visible]
        if len(parts) < 2:
            QMessageBox.information(self, tr("merge"), tr("merge_need"))
            return
        interactive = fuse is None
        # faces painted with the Cut brush mark the edges to join
        region = [m.mesh.transformed(m.matrix).vertices[np.unique(m.mesh.faces[m.selection])]
                  for m in parts if len(m.selection) == m.mesh.n_faces and m.selection.any()]
        region = np.vstack(region) if region else None
        only_selected = region is not None
        names = " + ".join(m.name for m in parts)
        name = None
        if fuse is None:
            choice = self._ask_merge_mode(region is not None, names if len(names) < 60 else f"{len(parts)} models")
            if choice is None:
                return
            fuse, gap, only_selected, name = choice
        self.cut.cancel()
        self.align.stop_picking()
        for m in parts:
            m.clear_selection()
        meshes = [m.mesh.transformed(m.matrix) for m in parts]
        joined = 0
        if fuse:
            from .fuse import fuse_meshes

            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                mesh, joined = fuse_meshes(meshes, gap or 1.0, fallback_colors=[m.color for m in parts],
                                           region=region if only_selected else None,
                                           progress=lambda t: (self.statusBar().showMessage(t),
                                                               QApplication.processEvents()))
            finally:
                QApplication.restoreOverrideCursor()
        else:
            mesh = merge_meshes(meshes, [m.color for m in parts])
        if not name:  # nothing typed
            label = "Fused" if fuse else "Merged"
            name = f"{label} - " + names if len(names) < 60 else f"{label} ({len(parts)} models)"
        for m in parts:
            m.set_visible(False)
        first = parts[0]
        merged = Model(name, mesh, color=None if first.material in MATERIALS else first.color,
                       material=first.material if first.material in MATERIALS else None)
        merged.dirty = True
        self._add_model(merged)
        self._case_touch("Fuse" if fuse else "Merge")
        self.panel.refresh_rows()
        self._models_changed()
        if fuse:
            self.statusBar().showMessage(tr("fuse_done", n=len(parts), joined=joined, faces=mesh.n_faces))
            if joined < len(parts) - 1 and interactive:
                QMessageBox.information(self, tr("merge"), tr("fuse_not_touching"))
        else:
            self.statusBar().showMessage(tr("merge_done", n=len(parts), faces=mesh.n_faces))

    def rename_model(self, model):
        from PySide6.QtWidgets import QInputDialog

        text, ok = QInputDialog.getText(self, tr("rename_model"), tr("model_name"), text=model.name)
        if ok:
            self.set_model_name(model, text)

    def set_model_name(self, model, text):
        text = " ".join(text.split())
        if not text or text == model.name:
            return
        model.name = text
        self._case_touch("Rename model")
        self.panel.refresh_rows()
        self._models_changed()

    def _ask_merge_mode(self, has_selection=False, names=""):
        """(fuse, gap, only selected edges, name) or None when cancelled. The choice is remembered, not the name."""
        from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QLineEdit,
                                       QRadioButton, QVBoxLayout)

        dlg = QDialog(self)
        dlg.setWindowTitle(tr("merge"))
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(tr("merge_name")))
        name = QLineEdit()
        name.setObjectName("mergeName")
        name.setPlaceholderText(names)
        name.setClearButtonEnabled(True)
        lay.addWidget(name)
        lay.addSpacing(6)
        r_combine = QRadioButton(tr("merge_combine"))
        r_fuse = QRadioButton(tr("merge_fuse"))
        lay.addWidget(r_combine)
        lay.addWidget(r_fuse)
        info = QLabel(tr("merge_fuse_info"))
        info.setWordWrap(True)
        info.setStyleSheet("color: #9aa0a6;")
        lay.addWidget(info)
        form = QFormLayout()
        gap = QDoubleSpinBox()
        gap.setRange(0.1, 5.0)
        gap.setSingleStep(0.1)
        gap.setDecimals(1)
        gap.setSuffix(" mm")
        gap.setValue(float(self.settings.value("fuse_gap", 1.0)))
        form.addRow(tr("fuse_gap"), gap)
        lay.addLayout(form)
        from PySide6.QtWidgets import QCheckBox

        only_sel = QCheckBox(tr("fuse_only_selected"))
        only_sel.setChecked(has_selection)
        only_sel.setEnabled(has_selection)
        lay.addWidget(only_sel)
        hint = QLabel(tr("fuse_selection_hint"))
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #9aa0a6;")
        lay.addWidget(hint)
        fuse_on = str(self.settings.value("merge_fuse", "true")).lower() == "true"
        (r_fuse if fuse_on else r_combine).setChecked(True)
        gap.setEnabled(fuse_on)
        only_sel.setEnabled(has_selection and fuse_on)
        r_fuse.toggled.connect(lambda on: (gap.setEnabled(on), only_sel.setEnabled(on and has_selection)))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(lambda: dlg.accept())
        buttons.rejected.connect(lambda: dlg.reject())
        lay.addWidget(buttons)
        dlg.setMinimumWidth(380)
        name.setFocus()
        if dlg.exec() != QDialog.Accepted:
            return None
        self.settings.setValue("merge_fuse", "true" if r_fuse.isChecked() else "false")
        self.settings.setValue("fuse_gap", gap.value())
        return r_fuse.isChecked(), gap.value(), only_sel.isChecked(), " ".join(name.text().split())

    def _model_selected(self, row):
        m = self.active_model()
        if self.orient.active and m is not self.orient.model:
            self.orient.set_model(m)
        if self.a_builder.isChecked():
            self.builder_panel.selection_changed()
        if self.survey.active:
            self.survey.update()
        if self.a_repair.isChecked():
            self.repair_panel.refresh()
        for other in self.viewer.models:
            if other is not m and other.selection.any():
                other.clear_selection()
        self.cut.cancel()
        self.inspect_panel.refresh()
        self._update_info()
        self.viewer.render()

    TRANSPARENT = 0.35

    def _middle_click(self, x, y, ctrl, shift):
        """Shift + middle click: toggle see-through. Ctrl + middle click: hide."""
        if self.viewer.is_split:
            return
        m = self.viewer.model_at(x, y)
        if m is None:
            return
        if ctrl:
            m.set_visible(False)
            self.statusBar().showMessage(tr("hidden_model", name=m.name), 4000)
        else:
            m.set_opacity(1.0 if m.opacity < 0.99 else self.TRANSPARENT)
        self.panel.refresh_rows()
        self.viewer.render()
        self._models_changed()

    def _models_changed(self):
        self._case_touch()
        self.align_panel.refresh_models()
        self.section_panel.refresh_models()
        if self.section.active:
            self.section.update()
        self._update_info()

    def _remove_model(self):
        m = self.active_model()
        if m is None:
            return
        if QMessageBox.question(self, tr("remove_model"), tr("confirm_remove", name=m.name)) != QMessageBox.Yes:
            return
        self.align.stop_picking()
        row = self.viewer.models.index(m)
        self.viewer.remove_model(m)
        self.panel.remove_row(row)
        self.undo_stack = [u for u in self.undo_stack if u[0] is not m]
        self._case_touch("Remove model")
        self._models_changed()

    def _toggle_edges(self, on):
        for m in self.viewer.models:
            m.set_edges(on)
        self.viewer.render()

    def _toggle_parallel(self, on):
        self.settings.setValue("parallel_view", "true" if on else "false")
        self.viewer.set_parallel(on)

    def _toggle_flat(self, on):
        for m in self.viewer.models:
            m.set_flat(on)
        self.viewer.render()

    def _toggle_scan_colors(self, on):
        for m in self.viewer.models:
            m.set_show_colors(on)
        self.panel.refresh_rows()
        self.viewer.render()

    def _update_info(self):
        m = self.active_model()
        if m is None:
            self.panel.info.setText(tr("no_model"))
            return
        lo, hi = m.world_bounds()
        sx, sy, sz = hi - lo
        self.panel.info.setText(tr("info", faces=m.mesh.n_faces, verts=m.mesh.n_vertices, sx=sx, sy=sy, sz=sz))

    # ============================================================ saving
    def _ask_save_path(self, default_name, colored=False):
        default_name = re.sub(r'[\\/:*?"<>|]', "-", default_name).strip(" .") or "model"  # a typed name may hold these
        start = os.path.join(self._last_dir or "", default_name + (".ply" if colored else ".stl"))
        filt = tr("save_filter")
        if colored:  # offer PLY first so the scan colors are kept
            filt = ";;".join(reversed(filt.split(";;")))
        path, chosen = QFileDialog.getSaveFileName(self, tr("save"), start, filt)
        if path and not path.lower().endswith(MESH_EXTENSIONS):
            path += ".ply" if "ply" in chosen.lower() else ".stl"
        return path

    def save_model(self):
        m = self.active_model()
        if m is None:
            QMessageBox.information(self, tr("save"), tr("select_model_first"))
            return
        path = self._ask_save_path(m.name, m.has_colors)
        if path:
            save_mesh(path, m.mesh, m.matrix)
            m.dirty = False
            self.statusBar().showMessage(tr("saved", path=path))
        return bool(path)

    def save_merged(self):
        visible = [m for m in self.viewer.models if m.visible]
        if not visible:
            return
        path = self._ask_save_path("merged", any(m.has_colors for m in visible))
        if path:
            save_mesh(path, merge_meshes([m.mesh.transformed(m.matrix) for m in visible], [m.color for m in visible]))
            for m in visible:
                m.dirty = False
            self.statusBar().showMessage(tr("saved", path=path))

    # ============================================================== undo
    def push_undo(self, model: Model):
        model.dirty = True
        self._case_touch(self._tool_label())
        self.undo_stack.append((model, model.mesh, model.matrix.copy(), None, model.selection.copy()))
        self._trim_undo()

    def push_selection_undo(self, model: Model):
        """Remember the face selection before a brush stroke / lasso / points cut etc."""
        self.undo_stack.append((model, None, None, model.selection.copy(), None))
        self._trim_undo()

    def _trim_undo(self):
        # keep the last UNDO_LIMIT geometry steps; selection steps are cheap, allow more
        if len(self.undo_stack) > UNDO_LIMIT * 4:
            del self.undo_stack[: len(self.undo_stack) - UNDO_LIMIT * 4]

    def undo(self):
        if self.cut.active and self.cut.poly3d:
            self.cut.remove_last_point()
            return
        if not self.undo_stack:
            self.statusBar().showMessage(tr("nothing_to_undo"), 3000)
            return
        model, mesh, matrix, selection, kept_selection = self.undo_stack.pop()
        if selection is None:
            self._case_touch("Undo")
        if model not in self.viewer.models:
            return
        if selection is not None:
            if len(selection) == model.mesh.n_faces:
                model.set_selection(selection)
        else:
            if mesh is not model.mesh:
                model.set_mesh(mesh)
                # show again what was deleted
                if kept_selection is not None and len(kept_selection) == mesh.n_faces:
                    model.set_selection(kept_selection)
            model.set_matrix(matrix)
        self.viewer.render()
        self._tools_changed()

    # ============================================================= tools
    def _toggle_align(self, on):
        if on:
            self.stack.setCurrentWidget(self.align_panel._scroll)
            self.tools_dock.setWindowTitle(tr("align_title"))
            self.tools_dock.show()
            self.align_panel.refresh_models()
        else:
            self.align.stop_picking()
            if not self._any_panel_tool():
                self.tools_dock.hide()

    def _toggle_section(self, on):
        if on:
            self.align.stop_picking()
            self.stack.setCurrentWidget(self.section_panel._scroll)
            self.tools_dock.setWindowTitle(tr("section_title"))
            self.tools_dock.setMinimumWidth(380)
            self.tools_dock.show()
            self.section_panel.refresh_models()
            self.section.activate()
        else:
            self.section.deactivate()
            self.tools_dock.setMinimumWidth(300)
            if not self._any_panel_tool():
                self.tools_dock.hide()

    def _toggle_repair(self, on):
        if on:
            self.align.stop_picking()
            self.stack.setCurrentWidget(self.repair_panel._scroll)
            self.tools_dock.setWindowTitle(tr("repair_tab"))
            self.tools_dock.show()
            self.repair_panel.set_active(True)
            self.repair_panel.refresh()
        else:
            self.repair_panel.set_active(False)
            if not self._any_panel_tool():
                self.tools_dock.hide()

    def open_repair(self, tool="cut"):
        """Open the Repair tab with a given tool (cut / build / smooth)."""
        self.repair_panel.set_tool(tool)
        if not self.a_repair.isChecked():
            self.a_repair.setChecked(True)

    def _sculpt_changed(self):
        if hasattr(self, "repair_panel"):
            self.repair_panel.sync()
            self._update_info()

    def _toggle_survey(self, on):
        if on:
            self.align.stop_picking()
            self.stack.setCurrentWidget(self.survey_panel._scroll)
            self.tools_dock.setWindowTitle(tr("survey_title"))
            self.tools_dock.show()
            self.survey.activate()
        else:
            self.survey.deactivate()
            if not self._any_panel_tool():
                self.tools_dock.hide()

    def _toggle_implant(self, on):
        if on:
            self.align.stop_picking()
            self.stack.setCurrentWidget(self.implant_panel._scroll)
            self.tools_dock.setWindowTitle("Implant")
            self.tools_dock.show()
            self.implant_panel.set_active(True)
        else:
            self.implant_panel.set_active(False)
            if not self._any_panel_tool():
                self.tools_dock.hide()

    def _toggle_inspect(self, on):
        if on:
            self.align.stop_picking()
            self.stack.setCurrentWidget(self.inspect_panel._scroll)
            self.tools_dock.setWindowTitle("Inspect")
            self.tools_dock.show()
            self.inspect_panel.set_active(True)
        else:
            self.inspect_panel.set_active(False)
            if not self._any_panel_tool():
                self.tools_dock.hide()

    def _toggle_angle(self, on):
        if on:
            self.align.stop_picking()
            self.stack.setCurrentWidget(self.angle_panel._scroll)
            self.tools_dock.setWindowTitle("Angle")
            self.tools_dock.show()
            self.angle_panel.set_active(True)
        else:
            self.angle_panel.set_active(False)
            if not self._any_panel_tool():
                self.tools_dock.hide()

    def _survey_changed(self):
        if hasattr(self, "survey_panel"):
            self.survey_panel.refresh()

    def _toggle_orient(self, on):
        if on:
            self.align.stop_picking()
            self.stack.setCurrentWidget(self.orient_panel._scroll)
            self.tools_dock.setWindowTitle(tr("orient_title"))
            self.tools_dock.show()
            self.orient.activate()
            self.orient_panel.refresh()
        else:
            self.orient.deactivate()
            if not self._any_panel_tool():
                self.tools_dock.hide()

    def _any_panel_tool(self):
        return any(a.isChecked() for a in (self.a_align, self.a_section, self.a_orient,
                                           self.a_builder, self.a_survey, self.a_repair, self.a_implant,
                                           self.a_inspect, self.a_angle))

    def _toggle_builder(self, on):
        if on:
            self.align.stop_picking()
            self.stack.setCurrentWidget(self.builder_panel._scroll)
            self.tools_dock.setWindowTitle(tr("builder_title"))
            self.tools_dock.show()
            self.builder_panel.set_active(True)
            self.builder_panel.refresh()
        else:
            self.builder_panel.set_active(False)
            if not self._any_panel_tool():
                self.tools_dock.hide()

    def _selected_models(self):
        """Models selected in the list (Ctrl+click), or the active one."""
        if not hasattr(self, "panel"):
            return []
        rows = self.panel.selected_rows()
        models = [self.viewer.models[r] for r in rows if r < len(self.viewer.models)]
        visible = [m for m in models if m.visible]
        if visible:  # hidden models in the selection (e.g. the scan behind a built model) are left out
            models = visible
        if not models:
            m = self.active_model()
            models = [m] if m is not None else []
        return models

    def _add_built(self, source, mesh, part=None, first=True):
        source.set_visible(False)
        suffix = f" - model {part}" if part else " - model"
        built = Model(f"{source.name}{suffix}", mesh, material="Stone - Yellow")
        built.dirty = True
        self._add_model(built)
        self._case_touch("Model")
        # select just the new model(s): pressing Create again must not rebuild from the results
        if first:
            self.model_list.clearSelection()
        self.model_list.item(self.model_list.count() - 1).setSelected(True)
        self.panel.refresh_rows()
        self._models_changed()

    def _orient_changed(self):
        if hasattr(self, "orient_panel"):
            self.orient_panel.refresh()
            self._update_info()

    def _section_changed(self):
        if hasattr(self, "section_panel"):
            self.section_panel.refresh_view()

    def _tools_changed(self):
        self.cut_panel.refresh()
        self.align_panel.refresh()
        if hasattr(self, "inspect_panel"):
            self.inspect_panel.refresh()
        if self.section.active:  # geometry or pose changed: rebuild the section
            self.section.update()
        if self.orient.active:
            self.orient.rebuild()
            self.orient_panel.refresh()
        if self.survey.active and not getattr(self, "_in_survey", False):
            self._in_survey = True
            try:
                self.survey.update()
            finally:
                self._in_survey = False
        self._update_info()

    def _cut_mode(self, mode):
        if self.cut.active:
            self.cut_panel.set_mode(mode)

    def _brush_size(self, factor):
        if self.cut.active:
            self.cut.set_radius(self.cut.radius * factor)

    def _key_delete(self):
        if self.cut.active:
            self.cut.delete_selection()
        elif self.a_inspect.isChecked():
            self.inspect_panel.tri.delete()

    def _key_escape(self):
        if self.cut.active:
            if self.cut.poly3d or self.cut._lasso:
                self.cut.cancel()
                self.viewer.render()
            else:
                self.cut.clear()
        elif self.align.picking:
            self.align.stop_picking()

    def _key_enter(self):
        if self.cut.active:
            self.cut.close_polygon()

    def _key_backspace(self):
        if self.cut.active:
            self.cut.remove_last_point()
        elif self.align.picking:
            self.align.undo_point()

    # ======================================================= drag & drop
    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        paths = [u.toLocalFile() for u in ev.mimeData().urls() if u.toLocalFile().lower().endswith(MESH_EXTENSIONS)]
        if paths:
            self.open_files(paths)

    def _confirm_unsaved(self) -> bool:
        """Ask before closing when models were changed and not saved. False = stay open."""
        if self.case is not None:  # a case saves every step by itself
            self._case_flush(force=True)
            return True
        dirty = [m for m in self.viewer.models if m.dirty]
        if not dirty:
            return True
        names = "\n".join("  \u2022 " + m.name for m in dirty[:12]) + ("\n  ..." if len(dirty) > 12 else "")
        box = QMessageBox(QMessageBox.Warning, tr("unsaved_title"), tr("unsaved_msg", names=names),
                          QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, self)
        box.setDefaultButton(QMessageBox.Save)
        answer = box.exec()
        if answer == QMessageBox.Discard:
            return True
        if answer != QMessageBox.Save:
            return False
        for m in dirty:
            path = self._ask_save_path(m.name, m.has_colors)
            if not path:
                return False  # save dialog cancelled: keep the program open
            save_mesh(path, m.mesh, m.matrix)
            m.dirty = False
            self._last_dir = os.path.dirname(path)
        return True

    # ============================================================== cases
    def _cases_root(self) -> str:
        return str(self.settings.value("cases/root", "") or default_root())

    def _recent_cases(self) -> list[str]:
        v = self.settings.value("cases/recent", [])
        v = [v] if isinstance(v, str) else list(v or [])
        return [p for p in v if p and os.path.isdir(p)]

    def _remember_case(self, path):
        recent = [path] + [p for p in self._recent_cases() if os.path.normcase(p) != os.path.normcase(path)]
        self.settings.setValue("cases/recent", recent[:12])

    def _tool_label(self) -> str:
        if self.a_repair.isChecked():
            return {"cut": "Cut", "build": "Add / Carve", "smooth": "Smooth"}.get(
                getattr(self.repair_panel, "tool", ""), "Repair")
        if self.a_builder.isChecked():
            return "Text" if self.builder_panel.place_btn.isChecked() else "Model"
        for a, label in ((self.a_align, "Align"), (self.a_orient, "Orient"), (self.a_survey, "Undercut"),
                         (self.a_section, "Section"), (self.a_inspect, "Inspect")):
            if a.isChecked():
                return label
        return "Edit"

    def _case_touch(self, label=None):
        """Something changed: save the case shortly (a new step when ``label`` is given)."""
        if getattr(self, "case", None) is None or getattr(self, "_loading", False):
            return
        if label:
            self._case_label = label
        self._set_save_state("Saving...", "saving")
        self._case_timer.start(1200)

    def _model_state(self, m: Model) -> ModelState:
        h = mesh_hash(m.mesh)
        if m.path and getattr(m, "source_hash", None) == h and os.path.isfile(m.path):
            rel = None  # unchanged import: only the original file's location is kept
        else:
            h, rel = self.case.store_mesh(m.mesh, h)
        return ModelState(name=m.name, hash=h, mesh_file=rel, source=m.path,
                          matrix=[float(x) for x in np.asarray(m.matrix).ravel()], material=m.material,
                          color=[float(c) for c in m.color], opacity=float(m.opacity), visible=bool(m.visible))

    MERGE_STEPS = {"Cut", "Add / Carve", "Smooth", "Orient", "Align", "Edit", "Undo", "Text"}

    def _case_flush(self, force=False):
        """Write the scene into the case: a new step, or the last step updated."""
        if self.case is None:
            return
        if not force and QApplication.mouseButtons() != Qt.NoButton:  # still dragging: later
            self._case_timer.start(800)
            return
        self._case_timer.stop()
        case = self.case
        label = self._case_label
        self._case_label = None
        try:
            states = [self._model_state(m) for m in self.viewer.models]
            if not case.steps:
                case.add_step(label or "Start", states)
            elif label is None:
                case.add_step(case.steps[-1]["label"], states, replace_last=True)
            else:
                last = case.steps[-1]
                import datetime as _dt

                try:
                    age = (_dt.datetime.now() - _dt.datetime.fromisoformat(last["time"])).total_seconds()
                except (KeyError, ValueError):
                    age = 1e9
                same = last.get("label") == label and label in self.MERGE_STEPS and age < 90
                case.add_step(label, states, replace_last=same)
                if same:
                    case.cleanup()
            for m in self.viewer.models:
                m.dirty = False
            self._set_save_state(f"Saved · step {case.steps[-1]['n']}", "saved")
        except Exception as exc:  # noqa: BLE001
            import traceback

            from .diagnostics import log

            log("case save failed\n" + traceback.format_exc())
            self._set_save_state("Not saved!", "error")
            self.statusBar().showMessage(f"Could not save the case: {exc}", 10000)

    def _set_save_state(self, text, state):
        from .theme import set_state

        self.save_lbl.setText(text)
        set_state(self.save_lbl, state)

    def _update_case_ui(self):
        c = self.case
        self.setWindowTitle(f"ProVixel - {c.info.title()}" if c else "ProVixel - Quick view")
        if c is None:
            self.case_btn.setText("Quick view\nNo case - click for cases")
        else:
            sub = " · ".join(x for x in (c.info.doctor, c.info.work_type, c.info.teeth and "Teeth " + c.info.teeth) if x)
            self.case_btn.setText(f"{c.info.patient}\n{sub or c.info.date}")
        self.a_history_tb.setEnabled(c is not None)
        for a in (self.a_case_info, self.a_case_history, self.a_case_folder, self.a_case_close):
            a.setEnabled(c is not None)
        self.a_case_save_as.setEnabled(c is None)
        if c is None:
            self._set_save_state("Quick view · not saved", "")
        elif c.steps:
            self._set_save_state(f"Saved · step {c.steps[-1]['n']}", "saved")
        else:
            self._set_save_state("Case open", "saved")

    def _clear_scene(self):
        self._loading = True
        try:
            self._clear_scene_now()
        finally:
            self._loading = False

    def _clear_scene_now(self):
        for a in (self.a_align, self.a_section, self.a_orient, self.a_repair, self.a_survey, self.a_builder,
                  self.a_implant, self.a_inspect, self.a_angle):
            if a.isChecked():
                a.setChecked(False)
        self.cut.cancel()
        self.align.stop_picking()
        for row in range(len(self.viewer.models) - 1, -1, -1):
            self.viewer.remove_model(self.viewer.models[row])
            self.panel.remove_row(row)
        self.undo_stack = []
        self._models_changed()
        self.viewer.render()

    def _leave_current(self) -> bool:
        """Before another case is opened: save the case, or ask about unsaved quick-view models."""
        if self.case is not None:
            self._case_flush(force=True)
            return True
        return self._confirm_unsaved()

    def new_case(self, info: CaseInfo | None = None, files=None, from_scene=False, root=None) -> bool:
        from .case_ui import CaseInfoDialog

        if info is None:
            dlg = CaseInfoDialog(self, title="Save as case" if from_scene else "New case")
            if dlg.exec() != QDialog.Accepted:
                return False
            info = dlg.info()
        if not from_scene and not self._leave_current():
            return False
        if from_scene and self.case is not None:
            self._case_flush(force=True)
        try:
            case = Case.create(root or self._cases_root(), info)
        except OSError as exc:
            QMessageBox.warning(self, "New case", f"Could not create the case folder:\n{exc}")
            return False
        if not from_scene:
            self._clear_scene()
        self.case = case
        self._remember_case(case.path)
        self._case_label = "Start"
        self._case_flush(force=True)
        self._update_case_ui()
        if files:
            self.open_files(files)
            self._case_flush(force=True)
        self.statusBar().showMessage(f"Case folder: {case.path}", 8000)
        return True

    def open_case(self, path: str | None = None) -> bool:
        from .case_ui import CaseBrowser

        if path is None:
            dlg = CaseBrowser(self._cases_root(), self)
            if dlg.exec() != QDialog.Accepted:
                return False
            if dlg.new_requested:
                return self.new_case()
            path = dlg.chosen
            if not path:
                return False
        try:
            case = Case.load(path)
            states = case.step_states()
        except (CaseError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "Open case", str(exc))
            return False
        if not self._leave_current():
            return False
        self._clear_scene()
        self.case = case
        self._remember_case(case.path)
        self._load_states(states)
        self._update_case_ui()
        self.statusBar().showMessage(f"Opened case {case.info.title()}  ({len(case.steps)} steps)", 8000)
        return True

    def _load_states(self, states):
        from .model import MATERIALS as _MAT

        self._loading = True
        QApplication.setOverrideCursor(Qt.WaitCursor)
        missing = []
        try:
            for s in states:
                try:
                    mesh = self.case.load_state_mesh(s)
                except (CaseError, OSError, ValueError) as exc:
                    missing.append(str(exc))
                    continue
                known = s.material in _MAT
                m = Model(s.name, mesh, path=s.source, color=None if known else s.color,
                          material=s.material if known else None)
                m.source_hash = s.hash if s.mesh_file is None else None
                self._add_model(m)
                m.set_matrix(np.array(s.matrix, float).reshape(4, 4))
                if s.opacity < 1.0:
                    m.set_opacity(s.opacity)
                if not s.visible:
                    m.set_visible(False)
            self.panel.refresh_rows()
            self.viewer.fit()
        finally:
            QApplication.restoreOverrideCursor()
            self._loading = False
        self._loading = True
        self._models_changed()
        self._loading = False
        self._case_timer.stop()
        self._case_label = None
        self._update_case_ui()
        if missing:
            QMessageBox.warning(self, "Open case", "\n\n".join(missing))

    def edit_case_info(self):
        from .case_ui import CaseInfoDialog

        if self.case is None:
            return
        dlg = CaseInfoDialog(self, self.case.info, title="Case information")
        if dlg.exec() != QDialog.Accepted:
            return
        self.case.info = dlg.info()
        self.case.save()
        self._update_case_ui()

    def case_history(self, restore: int | None = None):
        from .case_ui import HistoryDialog

        if self.case is None:
            return
        self._case_flush(force=True)
        if restore is None:
            dlg = HistoryDialog(self.case, self)
            if dlg.exec() != QDialog.Accepted or dlg.chosen is None:
                return
            restore = dlg.chosen
        try:
            states = self.case.step_states(restore)
        except (CaseError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "History", str(exc))
            return
        self._clear_scene()
        self._load_states(states)
        self._case_label = f"Restored step {restore}"
        self._case_flush(force=True)

    def open_case_folder(self):
        from .case_ui import open_folder

        if self.case is not None:
            open_folder(self.case.path)

    def close_case(self):
        if self.case is None:
            return
        self._case_flush(force=True)
        self.case.cleanup()
        self._clear_scene()
        self.case = None
        self._update_case_ui()

    def choose_cases_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Cases folder", self._cases_root())
        if path:
            self.settings.setValue("cases/root", path)
            self.statusBar().showMessage(f"New cases are saved in {path}", 8000)

    def start_screen(self, files=None):
        """First question when ProVixel starts: quick view, new case or open a case."""
        from .case_ui import StartDialog

        dlg = StartDialog(self._cases_root(), self._recent_cases(), self, files)
        dlg.exec()
        ok = False
        if dlg.choice == StartDialog.NEW:
            ok = self.new_case(files=files)
            files = None if ok else files
        elif dlg.choice == StartDialog.OPEN:
            ok = self.open_case()
        elif dlg.choice == StartDialog.RECENT and dlg.recent_path:
            ok = self.open_case(dlg.recent_path)
        if files:
            self.open_files(files)

    def closeEvent(self, ev):
        if not self._confirm_unsaved():
            ev.ignore()
            return
        self.panel.close()
        self.view_bar.close()
        self.viewer.Finalize()
        super().closeEvent(ev)


def _scrolled(panel):
    """Put a tool panel in a vertical scroll area so it is usable on short screens."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    area.setWidget(panel)
    panel._scroll = area
    return area


def _apply_dark_theme(app: QApplication):
    from .theme import apply_theme

    apply_theme(app)


def main(argv=None):
    from . import diagnostics

    argv = sys.argv if argv is None else argv
    # Python's cyclic garbage collector crashed the Windows build (access violation
    # while "Garbage-collecting", at random points during start-up). Normal reference
    # counting still frees memory, so the cycle collector is switched off.
    if not os.environ.get("PROVIEW_GC"):
        gc.disable()
    diagnostics.setup()
    diagnostics.log("starting")
    if sys.platform == "win32":  # own taskbar icon instead of the python one
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ProVixel.STLViewer")
        except Exception:  # noqa: BLE001
            pass
    app = QApplication.instance() or QApplication(argv)
    diagnostics.log("QApplication created")
    diagnostics.route_vtk_messages()
    app.setApplicationName("ProVixel")
    app.setWindowIcon(app_icon())
    settings = QSettings("ProVixel", "ProVixel")
    set_language("en")
    _apply_dark_theme(app)
    win = MainWindow(settings)
    diagnostics.log("main window created")
    win.show()
    diagnostics.log("main window shown")
    if "--selftest" in argv:
        i = argv.index("--selftest")
        out = argv[i + 1] if len(argv) > i + 1 else "selftest.png"
        QTimer.singleShot(1500, lambda: diagnostics.run_selftest(win, app, out))
        _exit_now(app.exec(), settings)
    files = [a for a in argv[1:] if a.lower().endswith(MESH_EXTENSIONS) and os.path.isfile(a)]
    QTimer.singleShot(300, lambda: win.start_screen(files))
    _exit_now(app.exec(), settings)


def _exit_now(code: int, settings: QSettings) -> None:
    """Leave without Python's shutdown clean-up and DLL unloading (both crash on Windows)."""
    from . import diagnostics

    settings.sync()
    for w in QApplication.topLevelWidgets():  # release the OpenGL context while everything is alive
        viewer = getattr(w, "viewer", None)
        if viewer is not None:
            try:
                viewer.Finalize()
            except Exception:  # noqa: BLE001
                pass
    diagnostics.log(f"exit {code}")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    try:
        import faulthandler

        faulthandler.disable()  # don't report driver threads torn down by the exit below
    except Exception:  # noqa: BLE001
        pass
    if sys.platform == "win32":
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.TerminateProcess(k32.GetCurrentProcess(), int(code) & 0xFFFFFFFF)
    os._exit(int(code))


if __name__ == "__main__":
    sys.exit(main())
