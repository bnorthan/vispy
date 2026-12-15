# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# Copyright (c) Vispy Development Team. All Rights Reserved.
# Distributed under the (new) BSD License. See LICENSE.txt for more info.
# -----------------------------------------------------------------------------
# vispy: testskip

"""
Fourier Shift with a Complex Volume
===================================

Shows a 3D Gaussian on the right and its FFT on the left. You can change
the width and shift of the Gaussian.

* width: as you increase the Gaussian's width, the FFT will narrow.
* shift: as you move the Gaussian, the magnitude and width of the FFT will
  remain the same, but you can see the phase change. A shift in space is a
  phase ramp in Fourier space: f(x - d) <-> F(k) exp(-2 pi i k.d / N).

Note: if method = 'average', rotating the viewing direction shows the
difference between 'phase_magnitude' (opacity from mean(abs(z)), as in
'magnitude') and 'phase_coherent' (opacity from abs(mean(z)), which cancels).
"""

import numpy as np

try:
    from PyQt6 import QtWidgets
    from PyQt6.QtCore import Qt
except ImportError:
    from PyQt5 import QtWidgets
    from PyQt5.QtCore import Qt

from vispy import app, scene
from vispy.color import Colormap
from vispy.visuals._complex import COMPLEX_MODE_IDS, PHASE_MODES

N = 64
SIGMA = np.sqrt(N / (2 * np.pi))
SIGMA_RANGE = (0.5, 12)
MAX_SHIFT = 16
METHODS = ['mip', 'average', 'attenuated_mip', 'minip', 'translucent', 'additive', 'iso']
SIGNED_CMAP = Colormap([[0.2, 0.4, 1], [0, 0, 0], [1, 0.3, 0.2]])

c = np.arange(N) - N // 2
Z, Y, X = np.meshgrid(c, c, c, indexing='ij')


def real_space(d, sigma):
    r2 = ((X - d[0]) / sigma[0])**2 + ((Y - d[1]) / sigma[1])**2 + ((Z - d[2]) / sigma[2])**2
    return np.exp(-r2 / 2).astype(np.float32)


def centered_fft(f):
    return np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(f))).astype(np.complex64)


canvas = scene.SceneCanvas(size=(1000, 520), bgcolor='black')
grid = canvas.central_widget.add_grid()
fft_view = grid.add_view(row=0, col=0, border_color='gray')
real_view = grid.add_view(row=0, col=1, border_color='gray')
f = real_space((0, 0, 0), (SIGMA,) * 3)
fft_volume = scene.visuals.ComplexVolume(centered_fft(f), parent=fft_view.scene)
fft_volume.attenuation = 0.05
real_volume = scene.visuals.Volume(f, clim=(0, 1), cmap='grays', parent=real_view.scene)
for view in (fft_view, real_view):
    view.camera = scene.TurntableCamera(fov=0, elevation=90, azimuth=0)
    view.camera.set_range(x=(0, N), y=(0, N), z=(0, N))


def sigma_from_slider(value):
    lo, hi = np.log(SIGMA_RANGE)
    return float(np.exp(lo + (hi - lo) * value / 1000))


def slider_from_sigma(sigma):
    lo, hi = np.log(SIGMA_RANGE)
    return round(1000 * (np.log(sigma) - lo) / (hi - lo))


class Window(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Fourier shift')
        layout = QtWidgets.QGridLayout(self)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 1)

        self.mode_box = QtWidgets.QComboBox()
        self.mode_box.addItems(list(COMPLEX_MODE_IDS))
        self.mode_box.setCurrentText('phase_magnitude')
        self.mode_box.currentTextChanged.connect(self.update_fft)
        self.method_box = QtWidgets.QComboBox()
        self.method_box.addItems(METHODS)
        self.method_box.currentTextChanged.connect(self.on_method)
        title = QtWidgets.QHBoxLayout()
        for widget in (QtWidgets.QLabel('FFT, mode:'), self.mode_box,
                       QtWidgets.QLabel('method:'), self.method_box):
            title.addWidget(widget)
        layout.addLayout(title, 0, 0)
        layout.addWidget(QtWidgets.QLabel('real space'), 0, 1, Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(canvas.native, 1, 0, 1, 2)
        layout.setRowStretch(1, 1)

        self.sliders, self.labels = {}, {}
        for col, kind in enumerate(['width', 'shift']):
            sliders = QtWidgets.QGridLayout()
            for row, axis in enumerate('xyz'):
                slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
                if kind == 'width':
                    slider.setRange(0, 1000)
                    slider.setValue(slider_from_sigma(SIGMA))
                else:
                    slider.setRange(-4 * MAX_SHIFT, 4 * MAX_SHIFT)
                slider.valueChanged.connect(self.on_change)
                label = QtWidgets.QLabel()
                label.setMinimumWidth(150)
                sliders.addWidget(QtWidgets.QLabel(f'{kind} {axis}:'), row, 0)
                sliders.addWidget(slider, row, 1)
                sliders.addWidget(label, row, 2)
                self.sliders[kind, axis] = slider
                self.labels[kind, axis] = label
            layout.addLayout(sliders, 2, col)
        self.on_change()

    def on_change(self, *_):
        sigma = [sigma_from_slider(self.sliders['width', a].value()) for a in 'xyz']
        shift = [self.sliders['shift', a].value() / 4 for a in 'xyz']
        for a, s, d in zip('xyz', sigma, shift):
            self.labels['width', a].setText(f'{s:.2f} voxels (FFT {N / (2 * np.pi * s):.2f})')
            self.labels['shift', a].setText(f'{d:+.2f} voxels')
        f = real_space(shift, sigma)
        real_volume.set_data(f)
        self.fft = centered_fft(f)
        self.update_fft()

    def on_method(self, method):
        fft_volume.method = method
        canvas.update()

    def update_fft(self, *_):
        mode = self.mode_box.currentText()
        fft_volume.set_data(self.fft)
        fft_volume.complex_mode = mode
        top = float(np.abs(self.fft).max())
        if mode in PHASE_MODES:
            fft_volume.cmap = 'phase'
        elif mode in ('magnitude', 'coherent'):
            fft_volume.cmap = 'grays'
        else:
            fft_volume.cmap = SIGNED_CMAP
        fft_volume.clim = (-top, top) if mode in ('real', 'imaginary') else (0, top)
        canvas.update()


if __name__ == '__main__':
    window = Window()
    window.resize(1100, 760)
    window.show()
    app.run()
