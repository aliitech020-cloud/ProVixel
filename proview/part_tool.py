"""'Copy part' box: copy a good scan body (or any part), match it to what is left of a damaged one, replace it."""
from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QApplication, QCheckBox, QPushButton

from .part_copy import (
    PartError,
    body_axis,
    copy_part,
    copy_selection,
    directions,
    fit_again,
    measure_part,
    place_part,
    replace_part,
)
from .platform_tool import PlatformBox


class PartBox(PlatformBox):
    TITLE = "Copy part (scan body)"
    STEPS = (("1. Copy a part", "Look from above (occlusal) and click the good scan body. To copy anything else, "
              "select its triangles first and click on them",
              "Look at the good scan body from above and click it. Or select triangles first, then click them."),
             ("2. Place on damaged", "Look from above and click a wall that is still good on the damaged part",
              "Look at the damaged part from above and click a wall of it that is still good."))
    SIZE = ("Copy width", 1.0, 40.0, 0.2, " mm", "How much around the long axis is copied")
    DEPTH = ("Copy height", 0.6, 30.0, 0.1, " mm", "How far down from the top is copied; it should end just above the gum")
    REPLACE = ("3. Replace the damaged part", "Takes the remains away and puts the copy there (Ctrl+Z undoes it)")
    HINT = "Copy a good scan body, then place it on a damaged one of the same type."

    def _extra(self, lay):
        self.again_btn = QPushButton("Fit again from here")
        self.again_btn.setToolTip("After moving or turning the copy by hand: settle it on the remains from there")
        self.again_btn.clicked.connect(lambda _=False: self.fit_again())
        lay.addWidget(self.again_btn)
        self.join = QCheckBox("Join to the gum")
        self.join.setChecked(True)
        self.join.setToolTip("On: one surface; the lowest part of the copy adapts to the gum. Off: the copy stays "
                             "exactly as it is, as a separate piece of the same model")
        lay.addWidget(self.join)

    def _draw(self):
        self.again_btn.setEnabled(self._target is not None)
        super()._draw()
        if self._source is not None and self._source[3] is not None:  # chosen by its triangles
            self.size.setEnabled(False)
            self.depth.setEnabled(False)

    def _source_pose(self):
        return self._source[1][0], self._source[1][1]

    # ------------------------------------------------------------ actions
    def copy_from(self, model, point, out):
        mesh, sel = model.mesh, None
        if len(model.selection) == mesh.n_faces and model.selection.any():
            at = np.linalg.norm(mesh.face_centroids()[model.selection] - point, axis=1).min()
            if at < 1.0:
                sel = model.selection.copy()
        try:
            F, centre = self._busy(lambda: body_axis(mesh, point, out))
            width, height = self._busy(lambda: measure_part(mesh, F, centre, point)) if sel is None else (1.0, 1.0)
        except Exception as exc:  # noqa: BLE001 - nothing was changed
            self._failed("copy", exc)
            return
        self._source, self._target, self.platform = (mesh, (F, centre, point), model.matrix.copy(), sel), None, None
        if sel is None:
            self._set(self.size, width)
            self._set(self.depth, height)
        else:
            model.clear_selection()
            self.on_change()
        self._copy()

    def _copy(self):
        if self._source is None:
            return
        mesh, (F, centre, point), _M, sel = self._source
        try:
            if sel is not None:
                self.platform = self._busy(lambda: copy_selection(mesh, sel, F, centre))
                self._say("The selected triangles are copied (blue). Now press 2.")
            else:
                self.platform = self._busy(
                    lambda: copy_part(mesh, F, centre, point, self.size.value(), self.depth.value()))
                self._say("Copied: the blue part. It should end just above the gum; change its height or width if not, "
                          "then press 2.")
        except Exception as exc:  # noqa: BLE001
            self.platform = None
            self._failed("copy", exc)
        self._draw()

    def _show(self, model, seat):
        self._target = (model, model.mesh, seat)
        self._set(self.lift, 0.0)
        self._set(self.turn, 0.0)
        text = (f"Placed: {100 * seat.covered:.0f}% of what is left of the old part lies on the copy, "
                f"{seat.error:.3f} mm apart on average. ")
        if seat.loose == "turn":
            text += "Too little is left to decide how far it is turned: check it, or correct Turn, then Fit again."
        elif seat.loose == "slide":
            text += "Too little is left to decide its height: check it, or correct Move up / down, then Fit again."
        elif seat.covered < 0.6:
            text += "That is little: check the green copy. Is it the same type? Try a click on another good wall."
        else:
            text += "Press 3 to replace."
        self._say(text)
        self._draw()

    def place_on(self, model, point, out):
        F, _centre = self._source_pose()
        A, B = self._source[2][:3, :3], model.matrix[:3, :3]
        self._say("Matching the copy to the remains (about 10 seconds)...")
        QApplication.processEvents()
        try:
            if abs(np.linalg.det(A) - np.linalg.det(B)) > 1e-3 * abs(np.linalg.det(A)):
                raise PartError("The two models have different scales")
            F0 = F @ A.T @ np.linalg.inv(B.T)
            if F0[2] @ out < 0.6 * np.linalg.norm(out):  # it lay in another direction in its own file
                F0 = directions(F0, out)
            seat = self._busy(lambda: place_part(self.platform, model.mesh, point, F0, self.status))
        except Exception as exc:  # noqa: BLE001
            self._target = None
            self._failed("place", exc)
            self._draw()
            return
        self._show(model, seat)

    def fit_again(self):
        if self._target is None:
            return
        model = self._target[0]
        try:
            seat = self._busy(lambda: fit_again(self.platform, model.mesh, self._seat()))
            if seat.match < 0.05:
                raise PartError("From here it does not fit; move it closer to the remains")
        except Exception as exc:  # noqa: BLE001
            self._failed("fit", exc)
            return
        self._show(model, seat)

    def apply(self):
        if self._target is None:
            return
        model = self._target[0]
        try:
            new, info = self._busy(
                lambda: replace_part(model.mesh, self.platform, self._seat(), self.join.isChecked(), self.status))
        except Exception as exc:  # noqa: BLE001
            self._failed("replace", exc)
            return
        self.push_undo(model)
        model.set_mesh(new)
        self._target = None
        self.on_change()
        self._draw()
        if info["joined"] or not self.join.isChecked():
            self._say("The part was replaced. Click the next damaged one, or press Analyze to check the model.")
        else:
            self._say("The part was replaced, but the gum is too far away to join it: it is a separate piece of the "
                      "model. A larger Copy height may reach the gum.")
