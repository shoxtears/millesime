"""Logistic regression of scikit-learn, typed. It ships no stubs, so it is used only here."""

# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression


def fit_l2(
    x: NDArray[np.float64], y: NDArray[np.bool_], weights: NDArray[np.float64], penalty: float
) -> tuple[list[float], float]:
    """Coefficients and intercept. `penalty` multiplies half the squared norm of the former.

    `y` must hold both classes.
    """
    model: Any = LogisticRegression(alpha=penalty, tol=1e-10, max_iter=10_000)
    model.fit(x, y, sample_weight=weights)
    return [float(c) for c in model.coef_[0]], float(model.intercept_[0])
