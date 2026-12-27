"""The gate: a penalised logistic regression over the features, a threshold and the decision.

A violation of the verifier means "not shown" whatever the model says, so the model is fitted
and used only on answers without one, and `violations` is not among its features.
"""

import hashlib
import math
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from millesime.abstain.features import Features
from millesime.abstain.logistic import fit_l2
from millesime.agent.confirmatory import Configuration
from millesime.schema import Answer

ABSTAIN_REASON = (
    "La réponse trouvée n'est pas assez sûre pour être affichée. Consultez le texte de l'article."
)
MODEL_FEATURES = ("top_score", "margin", "repaired", "date_confidence", "agreement")
# Errors are few, so the penalty is strong and fixed in advance rather than tuned on them.
PENALTY = 10.0
_CLIP = 1e-12

Row = tuple[Features, bool, str]
"""Features, whether the answer is an error, and the unit: article to fit, case to calibrate."""


class Gate(BaseModel, frozen=True):
    """Weights apply to standardised features and give the log-odds of an error."""

    system: str
    features: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    weights: tuple[float, ...]
    intercept: float
    threshold: float
    configuration: Configuration | None = None
    """What its calibration runs were set up as; None before calibration."""
    git_commit: str | None = None
    """The code that every run behind the gate was made with; the configuration holds none."""
    version: str

    def score(self, features: Features) -> float:
        """The estimated probability that the answer is not an error; higher is safer."""
        z = self.intercept + sum(
            weight * (float(getattr(features, name)) - mean) / scale
            for name, mean, scale, weight in zip(
                self.features, self.means, self.scales, self.weights, strict=True
            )
        )
        return 0.5 * (1 - math.tanh(z / 2))


def calibrated_for(configuration: Configuration) -> Configuration:
    """What a run and the calibration of its gate must share.

    The two samples, the version of the gate and a named share of the cases are about which
    run it is, not about what it answers.
    """
    return configuration.model_copy(update={"sample": 0, "gate": None, "first_cases": None})


# What makes a gate the one that was measured; the report and the service ask the same.
def issued_for(gate: Gate, system: str) -> bool:
    return gate.system == system


def intact(gate: Gate, version: str) -> bool:
    """The gate is `version`, and its content is still what that version names."""
    return stamp(gate).version == gate.version == version


def calibrated_on(gate: Gate, configurations: Iterable[Configuration]) -> bool:
    """Every one of `configurations` is the setup whose runs the threshold was set on."""
    return all(calibrated_for(c) == gate.configuration for c in configurations)


class Losses(BaseModel, frozen=True):
    """Leave-one-article-out log loss, each article weighing one."""

    model: float
    constant: float
    single: dict[str, float]


def fit(rows: Sequence[Row], *, system: str = "", judged_on: Collection[str] | None = None) -> Gate:
    """The model over all features, or the best single one if the model beats no constant.

    `judged_on` names the articles whose held-out loss decides; all by default. The threshold
    of a new gate shows nothing: `choose_threshold` sets it on calibration.
    """
    usable = _usable(rows)
    if not usable:
        raise ValueError("no shown answer without a violation: nothing to fit on")
    errors = sum(error for _, error, _ in usable)
    if errors in (0, len(usable)):
        # Nothing to learn from one class: a higher reranker score is taken as safer.
        return _gate(system, ("top_score",), (0.0,), (1.0,), (-1.0,), 0.0)
    measured = losses(usable, judged_on=judged_on)
    names: tuple[str, ...] = MODEL_FEATURES
    if measured.model >= measured.constant:
        names = (min(measured.single, key=lambda name: measured.single[name]),)
    means, scales, weights, intercept = _train(usable, names)
    return _gate(system, names, means, scales, weights, intercept)


def losses(rows: Sequence[Row], *, judged_on: Collection[str] | None = None) -> Losses:
    usable = _usable(rows)
    judged = {unit for _, _, unit in usable}
    if judged_on is not None:
        judged &= set(judged_on)
    if not judged or len({unit for _, _, unit in usable}) < 2:
        raise ValueError("leaving one article out needs two articles, one of them judged")
    return Losses(
        model=_held_out(usable, MODEL_FEATURES, judged),
        constant=_held_out(usable, (), judged),
        single={name: _held_out(usable, (name,), judged) for name in MODEL_FEATURES},
    )


def decide(answer: Answer, features: Features, gate: Gate) -> Answer:
    """The answer, or a refusal. Questions back and refusals pass through."""
    if answer.action != "answer":
        return answer
    if features.violations or gate.score(features) < gate.threshold:
        return Answer(action="refuse", reason=ABSTAIN_REASON)
    return answer


def save_gate(gate: Gate, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(gate.model_dump_json(indent=2) + "\n")


def load_gate(path: Path) -> Gate:
    return Gate.model_validate_json(path.read_bytes())


def stamp(gate: Gate) -> Gate:
    """The gate with a version that names its content."""
    content = gate.model_dump_json(exclude={"version"})
    return gate.model_copy(update={"version": hashlib.sha256(content.encode()).hexdigest()[:12]})


def _gate(
    system: str,
    features: tuple[str, ...],
    means: tuple[float, ...],
    scales: tuple[float, ...],
    weights: tuple[float, ...],
    intercept: float,
) -> Gate:
    return stamp(
        Gate(
            system=system,
            features=features,
            means=means,
            scales=scales,
            weights=weights,
            intercept=intercept,
            # No score exceeds 1, and only a certain one would reach it.
            threshold=math.nextafter(1.0, 2.0),
            version="",
        )
    )


def _usable(rows: Sequence[Row]) -> list[Row]:
    return [row for row in rows if not row[0].violations]


def _weights(rows: Sequence[Row]) -> NDArray[np.float64]:
    counts = Counter(unit for _, _, unit in rows)
    return np.array([1 / counts[unit] for _, _, unit in rows], dtype=np.float64)


def _matrix(rows: Sequence[Row], names: Sequence[str]) -> NDArray[np.float64]:
    values = [[float(getattr(features, name)) for name in names] for features, _, _ in rows]
    return np.array(values, dtype=np.float64).reshape(len(rows), len(names))


def _rate(y: NDArray[np.bool_], weights: NDArray[np.float64]) -> float:
    """The weighted error share, pulled towards one half so that no log loss is infinite."""
    return float((weights[y].sum() + 0.5) / (weights.sum() + 1))


def _train(
    rows: Sequence[Row], names: Sequence[str]
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], float]:
    """Means, scales, weights and intercept. A constant feature gets no weight."""
    x, w = _matrix(rows, names), _weights(rows)
    y = np.array([error for _, error, _ in rows], dtype=np.bool_)
    means = np.average(x, axis=0, weights=w)
    scales = np.sqrt(np.average((x - means) ** 2, axis=0, weights=w))
    scales[scales < 1e-9] = 1.0
    if not names or y.all() or not y.any():
        rate = _rate(y, w)
        coefficients, intercept = [0.0] * len(names), math.log(rate / (1 - rate))
    else:
        coefficients, intercept = fit_l2((x - means) / scales, y, w, PENALTY)
    return (
        tuple(map(float, means)),
        tuple(map(float, scales)),
        tuple(coefficients),
        intercept,
    )


def _held_out(rows: Sequence[Row], names: Sequence[str], judged: Collection[str]) -> float:
    total = 0.0
    for article in sorted(judged):
        training = [row for row in rows if row[2] != article]
        held = [row for row in rows if row[2] == article]
        means, scales, weights, intercept = _train(training, names)
        z = (_matrix(held, names) - np.array(means)) / np.array(scales) @ np.array(weights)
        p = np.clip(1 / (1 + np.exp(-(z + intercept))), _CLIP, 1 - _CLIP)
        y = np.array([error for _, error, _ in held])
        total += float(np.mean(-np.log(np.where(y, p, 1 - p))))
    return total / len(judged)
