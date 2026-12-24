"""HBOS (Histogram-Based Outlier Score; Goldstein & Dengel 2012) — own implementation.

A widely used practical baseline (PyOD's fastest detector): per-feature histograms
estimated on train; score = sum over features of -log(density). Feature independence
is assumed — that is exactly its weakness on correlated channels, and its strength
in speed. Windowed embedding (window>1) supplies temporal context.

Version 2 (v0.4) fixes two bin-lookup errors of version 1:

- values far outside the training range were scored with the density of the nearest edge
  bin, so an extreme value could look as normal as the training maximum. They now get the
  floor density of an unobserved bin. A margin of half a bin width is still tolerated,
  as in PyOD's ``tol=0.5``.
- values lying exactly on a bin edge (integer or binary channels) were looked up one bin
  below the one ``np.histogram`` had counted them in.
"""

from __future__ import annotations

import numpy as np

from tsad_forge.models._window import embed_windows
from tsad_forge.models.base import BaseDetector
from tsad_forge.models.registry import register_model

_MIN_DENSITY = 1e-6  # floor for bins that were never observed in training
_EDGE_TOL = 0.5  # out-of-range margin still counted in the edge bin, in bin widths


@register_model("hbos")
class HBOSDetector(BaseDetector):
    generation = "gen2"
    native_alignment = "end"
    model_version = 2

    def __init__(self, seed: int = 0, window: int = 10, n_bins: int = 20, **params) -> None:
        super().__init__(seed=seed, window=window, n_bins=n_bins, **params)
        self.window = window
        self.n_bins = n_bins

    def fit(self, X: np.ndarray) -> HBOSDetector:
        W = embed_windows(self._as_2d(X), min(self.window, len(X)))
        self.edges_ = []
        self.dens_ = []
        for j in range(W.shape[1]):
            hist, edges = np.histogram(W[:, j], bins=self.n_bins)
            dens = hist / max(int(hist.sum()), 1)
            self.edges_.append(edges)
            self.dens_.append(np.maximum(dens, _MIN_DENSITY))
        self._fitted = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X = self._as_2d(X)
        w = min(self.window, len(X))
        W = embed_windows(X, w)
        total = np.zeros(len(W))
        for j in range(W.shape[1]):
            x, edges = W[:, j], self.edges_[j]
            # side="right" matches np.histogram's half-open bins [a, b)
            idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, self.n_bins - 1)
            dens = self.dens_[j][idx]
            margin = _EDGE_TOL * (edges[1] - edges[0])
            unseen = (x < edges[0] - margin) | (x > edges[-1] + margin)
            total += -np.log(np.where(unseen, _MIN_DENSITY, dens))
        return self._points(total / W.shape[1], len(X), w)
