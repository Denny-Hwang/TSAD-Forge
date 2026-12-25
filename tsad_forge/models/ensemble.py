"""ForgeEnsemble (proposed): rank-consensus of cheap, diverse baseline detectors.

Motivation (our proposal, honestly framed): across TSB-AD and our own lite results,
no single simple detector wins everywhere, but *different* simple detectors fail on
*different* entities. Outlier-ensemble theory (Aggarwal & Sathe, 2017) says
averaging normalized scores of diverse, weakly correlated detectors reduces variance
without new hyperparameters. In the published Gen0-2 snapshot it does not beat the mean of
its own members (macro VUS-PR 0.320 vs 0.325), so read it as a reference row. This model averages the *rank-transformed* scores of
four cheap members spanning three mechanisms:

- sub_pca   (linear subspace reconstruction)
- sub_knn   (subsequence distance)
- iforest   (isolation / density)
- spectral_residual (frequency-domain saliency)

Rank transform makes members' score scales comparable without distribution
assumptions. Tied scores share their average rank (model version 2). Version 1 left the
order of ties to ``numpy.argsort``, whose default sort is not stable and differs between
platforms, so members with long constant stretches gave other results on another machine.

Members run with their default configs; total cost stays close to the slowest member.
Classified under gen0 ("baselines") — it is a reference point, not a novelty claim; any
model on the leaderboard should at least beat it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import rankdata

from tsad_forge.models.base import BaseDetector
from tsad_forge.models.registry import get_model, register_model

_MEMBERS = ("sub_pca", "sub_knn", "iforest", "spectral_residual")


def rank_consensus(scores: Sequence[np.ndarray], version: int = 2) -> np.ndarray:
    """Mean over members of each point's rank in [0, 1]; tied scores share their average rank.

    ``version=1`` is the old tie rule, kept only to re-score runs stored by model version 1.
    """
    last = max(len(scores[0]) - 1, 1)
    if version == 1:
        return np.sum([s.argsort().argsort() / last for s in scores], axis=0) / len(scores)
    # half-integers, so the sum is exact and equal consensus values stay equal
    return np.sum([rankdata(s, method="average") - 1 for s in scores], axis=0) / (
        last * len(scores)
    )


@register_model("ensemble_simple")
class ForgeEnsemble(BaseDetector):
    generation = "gen0"
    native_alignment = "end"  # 윈도우 멤버의 정렬로 전달된다
    model_version = 2  # 2: 동점은 평균 순위 (1은 플랫폼마다 다른 argsort 순서를 따랐다)

    def __init__(self, seed: int = 0, members: tuple[str, ...] = _MEMBERS, **params) -> None:
        super().__init__(seed=seed, members=list(members), **params)
        self.members = members

    def fit(self, X: np.ndarray) -> ForgeEnsemble:
        X = self._as_2d(X)
        self.models_ = [
            get_model(name, seed=self.seed, score_alignment=self.score_alignment)
            for name in self.members
        ]
        for m in self.models_:
            m.fit(X)
        self._fitted = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X = self._as_2d(X)
        return rank_consensus([m.score(X) for m in self.models_])
