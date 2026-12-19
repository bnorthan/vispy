# -*- coding: utf-8 -*-
# vispy: testskip
# -----------------------------------------------------------------------------
# Copyright (c) Vispy Development Team. All Rights Reserved.
# Distributed under the (new) BSD License. See LICENSE.txt for more info.
# -----------------------------------------------------------------------------
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "tifffile", "vispy", "PyQt6", "PyOpenGL"]
#
# [tool.uv.sources]
# vispy = { path = "../..", editable = true }
# ///
"""
MIP Depth Cutoff
================

This example shows the use of a mip_depth_cutoff in a volume rendered with MIP. 

We show a volume and a bounding box around it, however the bounding box may appear broken 
because a ray passing through dark background will have pseudo-random depth values that may
be in front of or behind the bounding box and changes ray to ray unpredictably.

The mip_depth_cutoff helps deal with this issue by setting the depth of pixels with a maximum below
to the back of the volume.  So bright structure will contribute to the depth buffer, but noisy dim background will not.

Data: light-sheet mouse embryo, BrainGlobe atlas kim_dev_mouse_e15-5_lsfm_20um
(Kronman et al., Nat Commun 2024), downloaded once (111 MB).

    uv run examples/scene/volume_mip_depth_cutoff.py
"""

import itertools
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import tifffile
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QApplication, QComboBox, QHBoxLayout, QLabel, QSlider,
                             QSpinBox, QVBoxLayout, QWidget)

import vispy
from vispy import scene
from vispy.util.quaternion import Quaternion

vispy.use("pyqt6")

ATLAS = "kim_dev_mouse_e15-5_lsfm_20um_v1.3"
URL = f"https://gin.g-node.org/brainglobe/atlases/raw/master/{ATLAS}.tar.gz"
FILE = Path.home() / ".cache" / "vispy-amip-demo" / "reference.tiff"


def load_volume():
    if not FILE.exists():
        print(f"Downloading {ATLAS} (111 MB)")
        FILE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL) as response:
            with tarfile.open(fileobj=response, mode="r|gz") as archive:
                for member in archive:
                    if member.name.endswith("reference.tiff"):
                        FILE.write_bytes(archive.extractfile(member).read())
                        break
    volume = tifffile.imread(FILE)
    nz, ny, nx = volume.shape
    volume = volume.reshape(nz // 2, 2, ny // 2, 2, nx // 2, 2).mean(axis=(1, 3, 5))
    return volume.astype(np.float32)


volume = load_volume()
slices = volume[[0, len(volume) // 2, -1]]
clim = (float(slices.min()), float(slices.max()))
# a little noise, so the background maxima are not all one value
volume += 100 * np.random.default_rng(0).standard_normal(volume.shape, dtype=np.float32)

canvas = scene.SceneCanvas(size=(700, 600), bgcolor="black")
view = canvas.central_widget.add_view()
view.camera = scene.ArcballCamera(fov=0)

vol = scene.visuals.Volume(volume, method="mip", clim=clim,
                           texture_format="auto", parent=view.scene)
low, high = vol._texture.clim_normalized
vol.mip_cutoff = low

size = np.array(volume.shape[::-1], dtype=float)
corners = np.array(list(itertools.product(*zip(0.1 * size, 0.9 * size))))
for a, b in itertools.combinations(corners, 2):
    if (a != b).sum() == 1:
        scene.visuals.Tube(np.linspace(a, b, 3), radius=0.01 * size.max(),
                           color="magenta", parent=view.scene)

view.camera.set_range()
view.camera.depth_value = 128 * np.linalg.norm(size)
view.camera._quaternion = Quaternion.create_from_axis_angle(0.6, 1, 0.3, 0)
view.camera.view_changed()


def set_cutoff(cutoff):
    vol.mip_depth_cutoff = low + (cutoff - clim[0]) / (clim[1] - clim[0]) * (high - low)


def set_blending(name):
    vol.update_gl_state(depth_test=name == "translucent")
    vol.update()


if __name__ == "__main__":
    app = QApplication([])
    slider = QSlider(Qt.Orientation.Horizontal)
    value = QSpinBox()
    value.setKeyboardTracking(False)
    for widget in (slider, value):
        widget.setRange(int(clim[0]), int(clim[1]))
    slider.valueChanged.connect(value.setValue)
    value.valueChanged.connect(slider.setValue)
    value.valueChanged.connect(set_cutoff)
    blending = QComboBox()
    blending.addItems(["translucent", "translucent_no_depth"])
    blending.currentTextChanged.connect(set_blending)
    window = QWidget()
    window.setWindowTitle("MIP depth cutoff")
    layout = QVBoxLayout(window)
    layout.addWidget(canvas.native)
    layout.addWidget(QLabel("depth cutoff"))
    row = QHBoxLayout()
    row.addWidget(slider)
    row.addWidget(value)
    layout.addLayout(row)
    layout.addWidget(QLabel("volume blending"))
    layout.addWidget(blending)
    window.show()
    app.exec()
