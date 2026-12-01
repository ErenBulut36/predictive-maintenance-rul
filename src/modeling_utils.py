"""Model serileştirme ve çok-katmanlı (FoldEnsemble) yardımcı sınıfları."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd


class FoldEnsemble:
    """GroupKFold boyunca eğitilmiş birden fazla regresörün ortalamasını alan sarmalayıcı."""

    def __init__(self, models: Sequence[object], feature_cols: Sequence[str], name: str) -> None:
        self.models: List[object] = list(models)
        self.feature_cols: List[str] = list(feature_cols)
        self.name: str = name

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Tüm katman modellerinin tahmin ortalamasını (0'dan küçük olmayacak şekilde) döndürür."""
        if isinstance(X, pd.DataFrame):
            X_in = X[self.feature_cols]
        else:
            X_in = X
        preds = np.mean([np.asarray(m.predict(X_in), dtype=np.float64) for m in self.models], axis=0)
        return np.clip(preds, 0.0, None)
