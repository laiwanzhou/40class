"""P54 T2 fixed-axis and supervision boundaries, using synthetic inputs only."""

import numpy as np
import pytest

from src.experiments import p54_support as p54


def test_modality_support_and_weights_use_valid_rows_but_prior_uses_entire_fit_pool():
    fit = p54.fit_support([3, 16, 3, 25], [True, True, True, False])
    assert fit.fallback_reason is None
    np.testing.assert_array_equal(np.flatnonzero(fit.fit_present), [3, 16])
    np.testing.assert_array_equal(fit.counts[[3, 16, 25]], [2, 1, 0])
    np.testing.assert_array_equal(fit.prior[[3, 16, 25]], [0.5, 0.25, 0.25])
    weights = fit.class_weights(power=1.0)
    assert weights.dtype == np.float32 and weights.shape == (40,)
    np.testing.assert_array_equal(weights[[3, 16]], [0.75, 1.5])
    assert not weights[~fit.fit_present].any()
    np.testing.assert_array_equal(
        p54.ridge_sample_weights([3, 16, 3], power=1.0), [0.75, 1.5, 0.75]
    )


def test_neural_export_keeps_raw_scores_and_masks_before_softmax_even_at_extreme_scale():
    fit = p54.fit_support([3, 25, 16, 3], [True, False, True, True])
    rows = np.full((2, 40), 10000.0, np.float32)
    rows[:, [3, 16]] = [[0.0, 0.0], [2.0, 0.0]]
    out = p54.neural_prediction(fit, [True, False, True], rows, temperature=2.0)
    np.testing.assert_array_equal(out.raw_logits[[0, 2]], rows)
    np.testing.assert_array_equal(out.logits[[0, 2]], rows / 2.0)
    np.testing.assert_array_equal(out.fit_present, fit.fit_present)
    np.testing.assert_array_equal(out.input_valid, [True, False, True])
    np.testing.assert_array_equal(out.probabilities[1], fit.prior)
    np.testing.assert_array_equal(out.probabilities[0, [3, 16]], [0.5, 0.5])
    assert out.probabilities[2, 3] == pytest.approx(0.7310585786)
    assert not out.probabilities[out.input_valid][:, ~fit.fit_present].any()
    np.testing.assert_allclose(out.probabilities.sum(axis=1), 1.0)
    assert not hasattr(out, "target_supported")
    with pytest.raises(TypeError):
        p54.neural_prediction(fit, [True, True], rows, labels=[3, 16])


def test_ridge_scatter_respects_model_class_order_and_source_row_floor():
    fit = p54.fit_support([16, 3, 39, 25], [True, True, True, False])
    out = p54.ridge_prediction(
        fit, [True, False, True], [[4.0, 1.0, 2.0], [1.0, 1.0, 1.25]], [39, 3, 16], temperature=2.0
    )
    np.testing.assert_array_equal(out.raw_logits[0, [3, 16, 39, 25]], [1.0, 2.0, 4.0, -2.0])
    assert not out.raw_logits[2, ~fit.fit_present].any()
    np.testing.assert_array_equal(out.logits[0, [3, 16, 39, 25]], [0.5, 1.0, 2.0, -1.0])
    assert out.probabilities[0, 25] > 0  # Source floor, not a hard mask.
    np.testing.assert_array_equal(out.probabilities[1], fit.prior)
    np.testing.assert_allclose(out.probabilities.sum(axis=1), 1.0)
    binary = p54.fit_support([9, 16], [True, True])
    scores = p54.ridge_prediction(binary, [True, True], [-0.5, 2.0], [9, 16])
    np.testing.assert_array_equal(scores.raw_logits[:, [9, 16]], [[0.5, -0.5], [-2.0, 2.0]])


def test_rf_two_consumer_profiles_distinguish_unseen_classes_and_zero_votes():
    fit = p54.fit_support([0, 35, 25], [True, True, False])
    arguments = fit, [True, False], [[0.0, 1.0]], [35, 0]
    target = p54.rf_prediction(*arguments, profile="fit_teacher_target")
    terminal = p54.rf_prediction(*arguments, profile="terminal_export")
    assert target.logits[0, 25] == -1e6
    assert target.logits[0, 35] == terminal.logits[0, 35] == terminal.logits[0, 25] == np.log(1e-12)
    assert target.logits[0, 0] == terminal.logits[0, 0] == 0.0
    for out in (target, terminal):
        np.testing.assert_array_equal(out.probabilities[1], fit.prior)
        np.testing.assert_allclose(out.probabilities.sum(axis=1), 1.0)
    with pytest.raises(ValueError):
        p54.rf_prediction(*arguments, profile="unclear")
    with pytest.raises(ValueError):
        p54.rf_prediction(fit, [True], [[0.0, 0.0]], [35, 0], profile="terminal_export")


@pytest.mark.parametrize(
    ("fit_valid", "reason"),
    [
        ([False, False, False], "no_valid_fit_rows"),
        ([True, False, True], "single_fit_class"),
    ],
)
def test_unfittable_source_falls_back_without_changing_observed_input_availability(
    fit_valid, reason
):
    fit = p54.fit_support([8, 25, 8], fit_valid)
    out = p54.prior_prediction(fit, [False, True])
    assert out.fallback_reason == reason
    np.testing.assert_array_equal(out.input_valid, [False, True])
    np.testing.assert_array_equal(out.probabilities[:, [8, 25]], [[2 / 3, 1 / 3]] * 2)
    np.testing.assert_array_equal(out.fit_present, fit.fit_present)
    with pytest.raises(ValueError):
        p54.neural_prediction(fit, [True], np.zeros((1, 40)))
    with pytest.raises(ValueError):
        p54.fit_support(np.array([], dtype=int), np.array([], dtype=bool))
    with pytest.raises(ValueError):
        p54.prior_prediction(p54.fit_support([1, 2], [True, True]), [True])


def test_supervision_is_per_teacher_per_fold_and_distinct_from_input_validity():
    labels = [25, 25, 16, 0, 35, 35]
    a = p54.fit_support([0, 16, 35], [True] * 3).fit_present
    b = p54.fit_support([0, 25, 35], [True] * 3).fit_present
    singleton = p54.fit_support([35], [True]).fit_present
    by_row = np.stack([a, b, b, a, singleton, b])
    valid = [True, True, True, True, True, False]
    np.testing.assert_array_equal(
        p54.target_supported(labels, by_row), [False, True, False, True, True, True]
    )
    np.testing.assert_array_equal(
        p54.teacher_mask(labels, by_row, valid), [False, True, False, True, False, False]
    )
    np.testing.assert_array_equal(
        p54.teacher_mask(labels, a, valid), [False, False, True, True, True, False]
    )
    np.testing.assert_array_equal(
        p54.calibration_mask(labels, by_row, valid), [False, False, False, True, False, False]
    )


def test_kd_reduces_only_included_rows_and_zero_count_has_safe_gradients():
    import torch

    student = torch.zeros((3, 40), requires_grad=True)
    teacher = torch.full((3, 40), -1000.0)
    teacher[0, 3] = teacher[2, 16] = 0.0
    teacher[1] = float("nan")  # No usable target. Must be excluded before computing KL.
    loss, count = p54.distillation_loss(student, teacher, [True, False, True], temperature=2.0)
    assert count == 2
    assert loss.item() == pytest.approx(4 * np.log(40))
    loss.backward()
    assert not student.grad[1].any() and student.grad[0, 3] < 0 and student.grad[2, 16] < 0
    student.grad = None
    empty, count = p54.distillation_loss(student, teacher, [False] * 3, temperature=2.0)
    assert empty.item() == 0.0 and count == 0
    empty.backward()
    assert not student.grad.any()


def test_both_gates_protect_base_and_do_not_inject_unsupported_proposals():
    meta = np.zeros(40, bool)
    meta[[0, 3, 25]] = True  # The reserved class remains protected even if set by the caller.
    base = [25, 16, 0, 3, 0, 0, 3]
    gates = p54.gate_policy(base, meta, [True] * 5 + [False, True], [True] * 6 + [False])
    np.testing.assert_array_equal(gates.protected, [True, True, False, False, False, False, False])
    np.testing.assert_array_equal(gates.eligible, [False, False, True, True, True, False, False])
    all_open = [True] * 7
    group = gates.apply(base, [0, 3, 3, 16, 25, 3, 0], all_open)
    np.testing.assert_array_equal(group, [25, 16, 3, 3, 0, 0, 3])
    sequence = gates.apply(group, [3, 0, 25, 0, 16, 3, 0], all_open)
    np.testing.assert_array_equal(sequence, [25, 16, 3, 0, 0, 0, 3])
    with pytest.raises(TypeError):
        p54.gate_policy(base, meta, all_open, all_open, target_supported=all_open)
    assert not p54.gate_policy(base, np.arange(40) == 3, all_open, all_open).eligible.any()


def test_group_probabilities_are_expanded_without_smoothing_or_implicit_class_order():
    meta = np.isin(np.arange(40), [3, 35])
    gates = p54.gate_policy([25, 3], meta, [True, True], [True, True])
    probs = gates.group_probability([[0.5, 0.5], [0.75, 0.25]], [35, 3])
    assert probs.shape == (2, 40)
    assert not probs[:, ~meta].any()
    np.testing.assert_array_equal(probs[:, [3, 35]], [[0.5, 0.5], [0.25, 0.75]])
    with pytest.raises(ValueError):
        gates.group_probability([[0.5, 0.5], [0.75, 0.25]], [3, 25])


def test_sequence_breaks_at_public_barriers_and_falls_back_per_impossible_segment():
    base = [3, 25, 35, 16, 3, 35, 3, 35, 3, 35]
    meta = np.isin(np.arange(40), [3, 35])
    gates = p54.gate_policy(
        base, meta, [True] * 7 + [False, True, True], [True] * 8 + [False, True]
    )

    def decode(rows, classes):
        np.testing.assert_array_equal(classes, [3, 35])
        return {(0,): [1], (2,): [0], (9,): None}[tuple(rows)]

    # 4..6 is too long for two distinct labels. 9 has no finite path.
    previous = [3, 25, 35, 16, 35, 35, 3, 35, 3, 3]
    result, fallback_count = gates.sequence(previous, [np.arange(10)], decode)
    np.testing.assert_array_equal(result, [35, 25, 3, 16, 35, 35, 3, 35, 3, 3])
    assert fallback_count == 2
    with pytest.raises(ValueError):
        gates.sequence(previous, [[0], [0, 2]], decode)
    with pytest.raises(ValueError):
        gates.sequence(previous, [[0]], lambda rows, classes: [25])


def test_all_inputs_missing_keeps_every_prediction_on_the_same_fit_prior():
    fit = p54.fit_support([0, 0, 25, 16], [True, True, False, True])
    valid = np.zeros(3, bool)
    for out in (
        p54.ridge_prediction(fit, valid, np.empty((0, 2)), [0, 16]),
        p54.rf_prediction(fit, valid, np.empty((0, 2)), [0, 16], profile="terminal_export"),
        p54.neural_prediction(fit, valid, np.empty((0, 40))),
    ):
        np.testing.assert_array_equal(out.probabilities, np.tile(fit.prior, (3, 1)))
        assert not out.input_valid.any()
    with pytest.raises(ValueError):
        p54.neural_prediction(fit, valid, np.zeros((3, 40)))


@pytest.mark.parametrize("classes", [[0, 0], [0, 1], [0, 40], [-1, 0], [0.0, 16.0], [0]])
def test_class_mismatch_is_rejected_instead_of_scattering_to_wrong_columns(classes):
    fit = p54.fit_support([0, 16], [True, True])
    with pytest.raises(ValueError):
        p54.ridge_prediction(fit, [True], [[0.0, 1.0]], classes)
    with pytest.raises(ValueError):
        p54.rf_prediction(fit, [True], [[0.0, 1.0]], classes, profile="fit_teacher_target")


def test_invalid_axes_are_rejected_before_any_fallback_or_calibration():
    fit = p54.fit_support([0, 16], [True, True])
    with pytest.raises(ValueError):
        p54.fit_support([0, 16], [1, 0])
    with pytest.raises(ValueError):
        p54.neural_prediction(fit, [True], np.zeros((1, 39)))
    with pytest.raises(ValueError):
        p54.neural_prediction(fit, [True], np.full((1, 40), np.nan))
    with pytest.raises(ValueError):
        p54.target_supported([1], np.ones((2, 40), bool))
    with pytest.raises(ValueError):
        p54.target_supported([-1], fit.fit_present)
    with pytest.raises(ValueError):
        p54.FitSupport(fit.counts, np.ones(39) / 39)
    with pytest.raises(ValueError):
        p54.FitSupport(fit.counts, np.zeros(40))
    with pytest.raises(ValueError):
        p54.FitSupport(fit.counts, np.eye(40)[0])
