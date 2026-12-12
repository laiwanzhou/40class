"""P54 T2 support policy. Callers supply authorized arrays, never paths or estimators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


N_CLASSES = 40
RARE_CLASS = 25


def _ids(values):
    values = np.asarray(values)
    if (
        values.ndim != 1
        or values.dtype.kind not in "iu"
        or np.any((values < 0) | (values >= N_CLASSES))
    ):
        raise ValueError("expected integer class IDs in 0..39")
    return values.astype(np.int64, copy=False)


def _mask(values, size=None):
    values = np.asarray(values)
    if values.dtype != np.bool_ or values.ndim != 1 or (size is not None and len(values) != size):
        raise ValueError("expected a boolean mask of matching length")
    return values


def _weights(counts, power):
    if not np.isfinite(power) or power < 0:
        raise ValueError("invalid class weight power")
    present = counts > 0
    weights = np.zeros(N_CLASSES, np.float64)
    if present.any():
        weights[present] = np.power(counts[present].mean() / counts[present], power)
    return weights


@dataclass(frozen=True)
class FitSupport:
    """Retain only aggregate statistics from S. Counts reflect the specific model's fit mask."""

    counts: np.ndarray
    prior: np.ndarray

    def __post_init__(self):
        counts = np.array(self.counts, copy=True)
        prior = np.array(self.prior, copy=True)
        if counts.shape != (N_CLASSES,) or counts.dtype.kind not in "iu" or np.any(counts < 0):
            raise ValueError("fit support requires 40 nonnegative integer counts")
        if (
            prior.shape != (N_CLASSES,)
            or prior.dtype.kind != "f"
            or not np.isfinite(prior).all()
            or np.any(prior < 0)
            or not np.isclose(prior.sum(), 1.0, atol=1e-6, rtol=0)
            or np.any(prior[counts > 0] == 0)
        ):
            raise ValueError("expected a normalized 40-class prior covering every fit class")
        counts.setflags(write=False)
        prior.setflags(write=False)
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "prior", prior)

    @property
    def fit_present(self):
        return self.counts > 0

    @property
    def fallback_reason(self):
        n = np.count_nonzero(self.counts)
        return "no_valid_fit_rows" if n == 0 else "single_fit_class" if n == 1 else None

    def class_weights(self, power):
        """P86: no rescaling of the nonzero weights after taking the power."""
        return _weights(self.counts, power).astype(np.float32)


def fit_support(labels, fit_valid) -> FitSupport:
    """Training only. Compute the fallback prior before restricting S to usable rows."""
    y = _ids(labels)
    valid = _mask(fit_valid, len(y))
    if not len(y):
        raise ValueError("an empty training population cannot supply a prior")
    counts = np.bincount(y[valid], minlength=N_CLASSES)
    prior = np.bincount(y, minlength=N_CLASSES) / len(y)
    return FitSupport(counts, prior)


def ridge_sample_weights(valid_labels, power):
    """P85: unit mean over the rows actually passed to Ridge."""
    y = _ids(valid_labels)
    weights = _weights(np.bincount(y, minlength=N_CLASSES), power)[y]
    return weights / weights.mean() if len(weights) else weights


@dataclass(frozen=True)
class Prediction:
    """Public N x 40 outputs. No per-row supervision is carried into prediction."""

    raw_logits: np.ndarray
    logits: np.ndarray
    probabilities: np.ndarray
    fit_present: np.ndarray
    input_valid: np.ndarray
    fallback_reason: str | None


def _matrix(values, rows, width):
    values = np.asarray(values)
    if (
        values.shape != (rows, width)
        or values.dtype.kind not in "fiu"
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "expected finite numeric values with matching valid rows and class columns"
        )
    return values.astype(np.float64, copy=False)


def _prior_arrays(fit, size):
    probability = np.tile(fit.prior, (size, 1))
    return probability, np.log(np.maximum(probability, 1e-12))


def _prediction(fit, valid, values, temperature, *, neural=False):
    from scipy.special import softmax

    if fit.fallback_reason:
        raise ValueError("unfittable model requires prior_prediction")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    scores = _matrix(values, valid.sum(), N_CLASSES)
    prob, raw = _prior_arrays(fit, len(valid))
    logits = raw.copy()
    raw[valid] = scores
    logits[valid] = scores / temperature
    scaled = logits[valid]
    if neural:
        # Exclude unsupported columns before the maximum to avoid underflow.
        scaled[:, ~fit.fit_present] = -np.inf
    prob[valid] = softmax(scaled, axis=1)
    return Prediction(raw, logits, prob, fit.fit_present, valid.copy(), None)


def neural_prediction(fit, input_valid, raw_logits, *, temperature=1.0) -> Prediction:
    """Only forward valid rows. Keep original 40-way logits alongside the masked posterior."""
    return _prediction(fit, _mask(input_valid), raw_logits, temperature, neural=True)


def _classes(fit, classes):
    classes = _ids(classes)
    if fit.fallback_reason or not np.array_equal(np.sort(classes), np.flatnonzero(fit.fit_present)):
        raise ValueError("model classes disagree with usable fit support")
    return classes


def ridge_prediction(fit, input_valid, scores, classes, *, temperature=1.0) -> Prediction:
    """Scatter valid-row P85 decision scores according to classes_, preserving source floors."""
    valid = _mask(input_valid)
    classes = _classes(fit, classes)
    scores = np.asarray(scores)
    if len(classes) == 2 and scores.ndim == 1:
        # sklearn collapses a binary decision_function to the signed margin of classes_[1].
        margin = _matrix(scores[:, None], valid.sum(), 1)
        scores = np.hstack((-margin, margin))
    scores = _matrix(scores, valid.sum(), len(classes))
    floor = scores.min(axis=1) - np.maximum(np.ptp(scores, axis=1), 1.0)
    raw = np.repeat(floor[:, None], N_CLASSES, axis=1)
    raw[:, classes] = scores
    return _prediction(fit, valid, raw, temperature)


def rf_prediction(fit, input_valid, probabilities, classes, *, profile) -> Prediction:
    """Use the v3 pure RF alignment only. Do not share either profile's missing-class floor."""
    from .imu_rf_teacher import aligned_rf_logits

    valid = _mask(input_valid)
    classes = _classes(fit, classes)
    values = _matrix(probabilities, valid.sum(), len(classes))
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("RF probabilities must sum to one")
    return _prediction(fit, valid, aligned_rf_logits(values, classes, profile), 1.0)


def prior_prediction(fit, input_valid) -> Prediction:
    """Explicit fallback for unfittable sources. Preserve the input mask for coverage."""
    if not fit.fallback_reason:
        raise ValueError("expected an empty or single-class fit mask")
    valid = _mask(input_valid)
    prob, logits = _prior_arrays(fit, len(valid))
    return Prediction(
        logits.copy(), logits, prob, fit.fit_present, valid.copy(), fit.fallback_reason
    )


# These operations consume labels from an authorized training or scoring view.
# Their outputs must stay separate from prediction artifacts and session building.
def target_supported(labels, fit_present):
    """Evaluate support only. For concatenated OOF, provide the corresponding [N,40] rows."""
    y = _ids(labels)
    support = np.asarray(fit_present)
    if support.dtype != np.bool_ or support.shape not in ((N_CLASSES,), (len(y), N_CLASSES)):
        raise ValueError("fit_present must be a boolean [40] vector or aligned [N,40] matrix")
    return support[y] if support.ndim == 1 else support[np.arange(len(y)), y]


def teacher_mask(labels, fit_present, input_valid):
    """Select a single teacher's class KD or pseudo-targets only, never CE or feature losses."""
    supported = target_supported(labels, fit_present)
    fitted = np.count_nonzero(fit_present, axis=-1) >= 2
    return supported & fitted & _mask(input_valid, len(supported))


def calibration_mask(labels, fit_present, eligible):
    """Supervised calibration/meta-fit only. Intersect public eligibility after candidate generation."""
    return teacher_mask(labels, fit_present, eligible) & (np.asarray(labels) != RARE_CLASS)


def distillation_loss(student_logits, teacher_logits, mask, *, temperature):
    """Training only. Return P86 KL batchmean and the participating row count for one teacher."""
    import torch
    from torch.nn import functional as F

    if (
        student_logits.ndim != 2
        or student_logits.shape[1] != N_CLASSES
        or teacher_logits.shape != student_logits.shape
    ):
        raise ValueError("distillation requires aligned [N,40] logits")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    keep = torch.as_tensor(mask, device=student_logits.device)
    if keep.dtype != torch.bool or keep.shape != (len(student_logits),):
        raise ValueError("distillation requires one boolean per row")
    student = student_logits[keep]
    if not len(student):
        return student.sum(), 0
    teacher = teacher_logits[keep]
    loss = F.kl_div(
        F.log_softmax(student / temperature, dim=1),
        F.softmax(teacher / temperature, dim=1),
        reduction="batchmean",
    )
    return loss * temperature**2, len(student)


def gate_policy(safe_base, meta_present, input_valid, time_known) -> GatePolicy:
    """Public prediction side only. Freeze eligibility on the original P89 decision for both gates."""
    base = _ids(safe_base).copy()
    support = _mask(meta_present, N_CLASSES).copy()
    support[RARE_CLASS] = False
    valid = _mask(input_valid, len(base)) & _mask(time_known, len(base))
    eligible = valid & support[base] & (support.sum() >= 2)
    for vector in (base, support, eligible):
        vector.setflags(write=False)
    return GatePolicy(base, support, eligible)


@dataclass(frozen=True)
class GatePolicy:
    safe_base: np.ndarray
    meta_present: np.ndarray
    eligible: np.ndarray

    @property
    def protected(self):
        return ~self.meta_present[self.safe_base]

    def _current(self, previous):
        previous = _ids(previous)
        if (
            previous.shape != self.safe_base.shape
            or not self.meta_present[previous[self.eligible]].all()
        ):
            raise ValueError("invalid previous gate decisions")
        return np.where(self.eligible, previous, self.safe_base)

    def apply(self, previous, proposal, accept):
        """Apply G to safe_base or Q to the chosen G result. Reject unsupported proposals."""
        current = self._current(previous)
        candidate = _ids(proposal)
        if candidate.shape != current.shape:
            raise ValueError("gate proposal length mismatch")
        change = self.eligible & _mask(accept, len(current)) & self.meta_present[candidate]
        return np.where(change, candidate, current)

    def group_probability(self, probabilities, classes):
        """Expand the meta-classifier's output without probability floors on absent classes."""
        classes = _ids(classes)
        if len(classes) < 2 or not np.array_equal(
            np.sort(classes), np.flatnonzero(self.meta_present)
        ):
            raise ValueError("group classes disagree with meta support")
        p = _matrix(probabilities, len(self.safe_base), len(classes))
        if np.any((p < 0) | (p > 1)) or not np.allclose(p.sum(1), 1.0, atol=1e-6, rtol=0):
            raise ValueError("invalid group probabilities")
        full = np.zeros((len(p), N_CLASSES))
        full[:, classes] = p
        return full

    def sequence(self, previous, sessions, decode):
        """Split prevalidated time-ordered sessions on public barriers, then map local IDs back.

        decode(rows, class_ids) must use the restricted class axis for emissions and
        transitions and return local indices, or None when no legal path remains.
        The second return value counts failed segments, not individual samples.
        """
        output = self._current(previous)
        classes = np.flatnonzero(self.meta_present)
        classes.setflags(write=False)
        seen = np.zeros(len(output), bool)
        fallback_count = 0
        for session in sessions:
            rows = np.asarray(session)
            if (
                rows.ndim != 1
                or rows.dtype.kind not in "iu"
                or np.any((rows < 0) | (rows >= len(output)))
                or len(np.unique(rows)) != len(rows)
                or seen[rows].any()
            ):
                raise ValueError("invalid or overlapping session indices")
            seen[rows] = True
            boundaries = np.flatnonzero(np.diff(self.eligible[rows], prepend=False, append=False))
            for start, end in boundaries.reshape(-1, 2):
                part = rows[start:end]
                path = None if len(part) > len(classes) else decode(part, classes)
                if path is None:
                    fallback_count += 1
                    continue
                local = _ids(path)
                if (
                    len(local) != len(part)
                    or np.any(local >= len(classes))
                    or len(np.unique(local)) != len(part)
                ):
                    raise ValueError(
                        "decoder must return a no-repeat path on the restricted class axis"
                    )
                output[part] = classes[local]
        return output, fallback_count
