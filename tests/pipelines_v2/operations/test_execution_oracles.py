from __future__ import annotations

import json

import numpy as np
import pytest

from pipelines_v2.api import (
    Dataset,
    DirectionSpec,
    Example,
    LabelFieldsSpec,
    LabelMapSpec,
    PairDeltaSpec,
    PersistedProbeImportSpec,
    PersistedProbeInferenceSpec,
    ProbeSpec,
    ProjectionSpec,
    SectionSelector,
    TokenPooling,
    TokenSelector,
)
from pipelines_v2.api import PatchComparisonSpec, TransferProbeSpec
from pipelines_v2.core.types import SpecValidationError
from pipelines_v2.operations.execution.common import collapse_matrix_by_group
from pipelines_v2.operations.execution.derive import run_label_fields, run_label_map, run_pair_delta
from pipelines_v2.operations.execution.interventions import run_patch_comparison
from pipelines_v2.operations.execution.projections import run_projection
from pipelines_v2.operations.execution.readouts import (
    _make_activation_logreg,
    class_direction_similarity,
    extract_class_directions,
    run_persisted_probe_import,
    run_persisted_probe_inference,
    run_probe,
    run_transfer_probe,
)
from pipelines_v2.operations.execution.representation import run_direction
from tests.pipelines_v2.factories import feature_ref_from_payload, residual_feature_payload


@pytest.mark.unit
@pytest.mark.interp
def test_direction_and_pair_delta_have_known_vector_answers_without_toy_engine() -> None:
    dataset = Dataset.from_examples(
        [
            Example(
                key="case_a_negative",
                prompt="unused",
                labels={"side": "negative", "family": "size", "split": "train"},
                cases={"pair": "case_a"},
                case_key="case_a",
            ),
            Example(
                key="case_a_positive",
                prompt="unused",
                labels={"side": "positive", "family": "size", "split": "train"},
                cases={"pair": "case_a"},
                case_key="case_a",
            ),
            Example(
                key="case_b_negative",
                prompt="unused",
                labels={"side": "negative", "family": "activity", "split": "test"},
                cases={"pair": "case_b"},
                case_key="case_b",
            ),
            Example(
                key="case_b_positive",
                prompt="unused",
                labels={"side": "positive", "family": "activity", "split": "test"},
                cases={"pair": "case_b"},
                case_key="case_b",
            ),
        ]
    )
    feature = feature_ref_from_payload(
        residual_feature_payload(
            rows={
                "case_a_negative": [[0.0, 1.0]],
                "case_a_positive": [[2.0, 1.0]],
                "case_b_negative": [[1.0, -2.0]],
                "case_b_positive": [[3.0, -2.0]],
            }
        )
    )

    direction = run_direction(
        DirectionSpec(
            feature=feature,
            positive=dataset.labels("side").equals("positive"),
            negative=dataset.labels("side").equals("negative"),
            tokens=TokenSelector.full_sequence(),
            pooling=TokenPooling.mean(),
        )
    )

    layer = direction.payload["layers"]["0"]
    assert layer["raw_vector"] == pytest.approx([2.0, 0.0])
    assert layer["vector"] == pytest.approx([1.0, 0.0])
    assert layer["norm"] == pytest.approx(2.0)
    assert direction.example_coverage["example_keys"] == [
        "case_a_negative",
        "case_a_positive",
        "case_b_negative",
        "case_b_positive",
    ]

    pair_delta = run_pair_delta(
        PairDeltaSpec(
            feature=feature,
            case=dataset.cases("pair"),
            positive=dataset.labels("side").equals("positive"),
            negative=dataset.labels("side").equals("negative"),
            labels={"family": dataset.labels("family"), "split": dataset.labels("split")},
            tokens=TokenSelector.full_sequence(),
            pooling=TokenPooling.mean(),
        )
    )

    delta_layer = pair_delta.features["delta"]["layers"]["0"]
    assert sorted(delta_layer) == ["case_a", "case_b"]
    np.testing.assert_allclose(delta_layer["case_a"]["values"], [[2.0, 0.0]])
    np.testing.assert_allclose(delta_layer["case_b"]["values"], [[2.0, 0.0]])
    assert pair_delta.labels["family"]["values"] == {"case_a": "size", "case_b": "activity"}
    assert pair_delta.labels["split"]["values"] == {"case_a": "train", "case_b": "test"}


@pytest.mark.unit
@pytest.mark.interp
def test_probe_fixed_split_learns_separable_known_answer_and_persists_predictions_without_toy_engine() -> None:
    examples = []
    rows = {}
    test_keys = set()
    values = list(range(-20, 0)) + list(range(1, 21))
    for index, value in enumerate(values):
        split = "test" if abs(value) % 5 == 0 else "train"
        label = "negative" if value < 0 else "positive"
        key = f"ex_{index}"
        if split == "test":
            test_keys.add(key)
        examples.append(Example(key=key, prompt="unused", labels={"class": label, "split": split}))
        rows[key] = [[float(value), float(-value)]]
    dataset = Dataset.from_examples(examples)
    feature = feature_ref_from_payload(residual_feature_payload(rows=rows))

    result = run_probe(
        ProbeSpec(
            feature=feature,
            labels=dataset.labels("class"),
            split=dataset.labels("split"),
            train_values=("train",),
            test_values=("test",),
            tokens=TokenSelector.full_sequence(),
            pooling=TokenPooling.mean(),
            metrics=("accuracy", "balanced_accuracy", "auroc"),
            persist_predictions=True,
        )
    )

    layer = result.payload["layers"][0]
    assert layer["split_mode"] == "fixed"
    assert layer["accuracy"] == pytest.approx(1.0)
    assert layer["balanced_accuracy"] == pytest.approx(1.0)
    assert layer["auroc"] == pytest.approx(1.0)
    assert layer["test_prediction_count"] == len(test_keys)
    assert {row["example_key"] for row in layer["test_predictions"]} == test_keys
    assert result.payload["summary"]["best_layer"] == 0
    assert result.payload["summary"]["best_value"] == pytest.approx(1.0)


@pytest.mark.unit
@pytest.mark.interp
def test_probe_fixed_split_supports_staged_finetuning_without_toy_engine() -> None:
    examples = []
    rows = {}
    split_values = {
        "synthetic_train": [-8, -7, -6, -5, 5, 6, 7, 8],
        "dev_domain": [-4, -3, 3, 4],
        "test_domain": [-10, -9, 9, 10],
    }
    for split, values in split_values.items():
        for value in values:
            key = f"{split}_{value}"
            label = "negative" if value < 0 else "positive"
            examples.append(Example(key=key, prompt="unused", labels={"class": label, "split": split}))
            rows[key] = [[float(value), float(-value)]]
    dataset = Dataset.from_examples(examples)
    feature = feature_ref_from_payload(residual_feature_payload(rows=rows))

    spec = ProbeSpec(
        feature=feature,
        labels=dataset.labels("class"),
        split=dataset.labels("split"),
        train_values=("synthetic_train", "dev_domain"),
        train_stages=(("synthetic_train",), ("dev_domain",)),
        stage_epochs=(1, 3),
        test_values=("test_domain",),
        tokens=TokenSelector.full_sequence(),
        pooling=TokenPooling.mean(),
        metrics=("accuracy", "balanced_accuracy", "auroc"),
    )
    serialized = spec.to_dict()
    assert serialized["train_stages"] == [["synthetic_train"], ["dev_domain"]]
    assert serialized["stage_epochs"] == [1, 3]

    result = run_probe(spec)

    layer = result.payload["layers"][0]
    assert layer["split_mode"] == "fixed"
    assert layer["training_mode"] == "staged_finetune"
    assert layer["train_stages"] == [["synthetic_train"], ["dev_domain"]]
    assert layer["stage_epochs"] == [1, 3]
    assert layer["accuracy"] == pytest.approx(1.0)
    assert layer["balanced_accuracy"] == pytest.approx(1.0)
    assert layer["auroc"] == pytest.approx(1.0)


@pytest.mark.unit
@pytest.mark.interp
def test_persisted_probe_import_and_inference_replay_exported_linear_probe(tmp_path) -> None:
    examples = []
    rows = {}
    for index, value in enumerate(list(range(-20, 0)) + list(range(1, 21))):
        split = "test" if abs(value) % 5 == 0 else "train"
        label = "negative" if value < 0 else "positive"
        key = f"ex_{index}"
        examples.append(Example(key=key, prompt="unused", labels={"class": label, "split": split}))
        rows[key] = [[float(value), float(-value)]]
    dataset = Dataset.from_examples(examples)
    feature = feature_ref_from_payload(residual_feature_payload(rows=rows))

    exported = run_probe(
        ProbeSpec(
            feature=feature,
            labels=dataset.labels("class"),
            split=dataset.labels("split"),
            train_values=("train",),
            test_values=("test",),
            tokens=TokenSelector.full_sequence(),
            pooling=TokenPooling.mean(),
            metrics=("accuracy", "balanced_accuracy"),
            persist_model=True,
        )
    )
    probe_payload = exported.payload["persisted_probe"]
    assert probe_payload["layers"][0]["training_mode"] == "fixed_train_values"

    probe_path = tmp_path / "probe.json"
    probe_path.write_text(json.dumps(exported.payload), encoding="utf-8")
    imported = run_persisted_probe_import(PersistedProbeImportSpec(path=str(probe_path), name="known_answer_probe"))
    replayed = run_persisted_probe_inference(
        PersistedProbeInferenceSpec(
            feature=feature,
            probe=imported.payload,
            rows=dataset.labels("split").equals("test"),
            tokens=TokenSelector.full_sequence(),
            pooling=TokenPooling.mean(),
            emit_labels=True,
            score_name="known_answer",
        )
    )

    expected_test_count = sum(1 for example in examples if example.labels["split"] == "test")
    assert replayed.payload["summary"] == {
        "row_count": expected_test_count,
        "example_count": expected_test_count,
        "layer_count": 1,
        "positive_class": "positive",
    }
    assert {row["prediction"] for row in replayed.payload["rows"]} == {"negative", "positive"}
    assert all(row["probability_by_class"]["positive"] == pytest.approx(row["probability"]) for row in replayed.payload["rows"])
    assert sorted(replayed.labels) == [
        "known_answer__layer_0__prediction",
        "known_answer__layer_0__probability_positive",
    ]


@pytest.mark.unit
def test_label_map_and_label_fields_strict_modes_are_known_answer_checks() -> None:
    dataset = Dataset.from_examples(
        [
            Example(key="a", prompt="unused", labels={"family": "trade_size", "json": '{"action":"buy","size":"large"}'}),
            Example(key="b", prompt="unused", labels={"family": "observe_only", "json": {"action": "observe", "size": "none"}}),
        ]
    )

    mapped = run_label_map(
        LabelMapSpec(
            source=dataset.labels("family"),
            output_name="mode",
            mapping={"trade_size": "trade", "observe_only": "monitor"},
            strict=True,
        )
    )
    assert mapped.labels["mode"]["values"] == {"a": "trade", "b": "monitor"}

    fields = run_label_fields(
        LabelFieldsSpec(
            source=dataset.labels("json"),
            fields={"action": "action", "size": "size"},
            strict=True,
        )
    )
    assert fields.labels["action"]["values"] == {"a": "buy", "b": "observe"}
    assert fields.labels["size"]["values"] == {"a": "large", "b": "none"}

    with pytest.raises(SpecValidationError, match="missing mappings"):
        run_label_map(
            LabelMapSpec(
                source=dataset.labels("family"),
                output_name="mode",
                mapping={"trade_size": "trade"},
                strict=True,
            )
        )
    with pytest.raises(SpecValidationError, match="missing requested fields"):
        run_label_fields(
            LabelFieldsSpec(
                source=dataset.labels("json"),
                fields={"missing": "missing"},
                strict=True,
            )
        )


@pytest.mark.unit
def test_projection_scores_section_slices_against_known_coordinate_without_toy_engine() -> None:
    section_records = [
        {
            "name": "user_turn",
            "index": 0,
            "role": "user",
            "unit": "turn",
            "token_positions": [0, 1],
            "tags": {"speaker": "user"},
        },
        {
            "name": "assistant_turn",
            "index": 1,
            "role": "assistant",
            "unit": "turn",
            "token_positions": [2, 3],
            "tags": {"speaker": "assistant"},
        },
    ]
    feature = feature_ref_from_payload(
        residual_feature_payload(
            rows={
                "conv_a": [[1.0, 0.0], [3.0, 0.0], [0.0, 2.0], [0.0, 4.0]],
                "conv_b": [[-2.0, 0.0], [-4.0, 0.0], [0.0, -1.0], [0.0, -3.0]],
            },
            section_records=section_records,
        )
    )
    coordinate = {
        "kind": "coordinate_result",
        "name": "x_axis",
        "layers": {"0": {"vector": [1.0, 0.0]}},
    }

    result = run_projection(
        ProjectionSpec(
            feature=feature,
            coordinates=[coordinate],
            slices=SectionSelector.all(),
            pooling=TokenPooling.mean(),
            metric="signed_dot",
            summaries=("mean", "first_last_delta"),
            emit_labels=True,
        )
    )

    rows = {
        (row["example_key"], row["slice_name"]): row["score"]
        for row in result.payload["rows"]
    }
    assert set(rows) == {
        ("conv_a", "user_turn"),
        ("conv_a", "assistant_turn"),
        ("conv_b", "user_turn"),
        ("conv_b", "assistant_turn"),
    }
    assert rows[("conv_a", "user_turn")] == pytest.approx(2.0)
    assert rows[("conv_a", "assistant_turn")] == pytest.approx(0.0)
    assert rows[("conv_b", "user_turn")] == pytest.approx(-3.0)
    assert rows[("conv_b", "assistant_turn")] == pytest.approx(0.0)
    summaries = {
        row["example_key"]: row["metrics"]
        for row in result.payload["example_summaries"]
    }
    assert summaries["conv_a"]["mean"] == pytest.approx(1.0)
    assert summaries["conv_a"]["first_last_delta"] == pytest.approx(-2.0)
    assert summaries["conv_b"]["mean"] == pytest.approx(-1.5)
    assert summaries["conv_b"]["first_last_delta"] == pytest.approx(3.0)
    label_values = result.labels["projection__x_axis__layer_0__mean"]["values"]
    assert label_values["conv_a"] == pytest.approx(1.0)
    assert label_values["conv_b"] == pytest.approx(-1.5)


@pytest.mark.unit
@pytest.mark.interp
def test_direction_group_mean_excludes_members_that_match_neither_predicate() -> None:
    dataset = Dataset.from_examples(
        [
            Example(key="p1", prompt="unused", labels={"side": "positive"}, cases={"pair": "g1"}),
            # Same group as p1, in neither predicate. It must not move the positive group vector.
            Example(key="other", prompt="unused", labels={"side": "neutral"}, cases={"pair": "g1"}),
            Example(key="n1", prompt="unused", labels={"side": "negative"}, cases={"pair": "g2"}),
            Example(key="n2", prompt="unused", labels={"side": "negative"}, cases={"pair": "g2"}),
            # A group with no labeled member gives no row.
            Example(key="unused", prompt="unused", labels={"side": "neutral"}, cases={"pair": "g3"}),
        ]
    )
    feature = feature_ref_from_payload(
        residual_feature_payload(
            rows={
                "p1": [[1.0, 0.0]],
                "other": [[100.0, 100.0]],
                "n1": [[0.0, 1.0]],
                "n2": [[0.0, 3.0]],
                "unused": [[-50.0, 50.0]],
            }
        )
    )

    direction = run_direction(
        DirectionSpec(
            feature=feature,
            positive=dataset.labels("side").equals("positive"),
            negative=dataset.labels("side").equals("negative"),
            group_by=dataset.cases("pair"),
            tokens=TokenSelector.full_sequence(),
            pooling=TokenPooling.mean(),
        )
    )

    # g1 has only a positive side and g2 only a negative side: each gives one row for its side.
    assert direction.payload["layers"]["0"]["raw_vector"] == pytest.approx([1.0, -2.0])


@pytest.mark.unit
def test_collapse_matrix_by_group_rows_and_mixed_group_error() -> None:
    X = np.array([[1.0, 0.0], [100.0, 100.0], [0.0, 1.0], [7.0, 7.0]], dtype=np.float32)
    keys = ["p1", "other", "n1", "lonely"]
    groups = np.array(["g1", "g1", "g2", "g3"], dtype=object)

    collapsed, row_keys = collapse_matrix_by_group(X, keys, groups, positive_keys={"p1"}, negative_keys={"n1"})

    assert row_keys == ["positive::g1", "negative::g2"]
    np.testing.assert_allclose(collapsed, [[1.0, 0.0], [0.0, 1.0]])

    with pytest.raises(SpecValidationError, match="mixes positive and negative"):
        collapse_matrix_by_group(X, keys, groups, positive_keys={"p1"}, negative_keys={"other"})


def _class_cohort(seed: int, axes: tuple[int, ...], *, rows_per_class: int = 60) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(len(axes)), rows_per_class)
    means = np.zeros((len(axes), 12))
    for label, axis in enumerate(axes):
        means[label, axis] = 3.0
    return (means[y] + rng.normal(size=(len(y), 12))).astype(np.float32), y


def _fit_class_directions(X: np.ndarray, y: np.ndarray) -> dict[int, np.ndarray]:
    return extract_class_directions(_make_activation_logreg(C=1.0, seed=42).fit(X, y))


@pytest.mark.unit
@pytest.mark.interp
def test_multiclass_direction_similarity_compares_matched_class_directions() -> None:
    # Three cohorts with the same class structure. coef.mean(axis=0) of a multinomial
    # probe is about zero, so its cosine was noise (-0.01, 0.04 and 0.94 on these seeds).
    same = [_fit_class_directions(*_class_cohort(seed, (0, 1, 2))) for seed in (1, 2, 3)]
    assert class_direction_similarity(same[0], same[1]) > 0.7
    assert class_direction_similarity(same[0], same[2]) > 0.7
    assert class_direction_similarity(same[1], same[2]) > 0.7

    # The same classes read from unrelated dimensions point elsewhere.
    unrelated = _fit_class_directions(*_class_cohort(4, (6, 7, 8)))
    assert abs(class_direction_similarity(same[0], unrelated)) < 0.4

    # Classes are matched by label. A probe that lacks a class is compared on the shared ones.
    X, y = _class_cohort(5, (0, 1, 2))
    two_class = _fit_class_directions(X[y < 2], y[y < 2])
    assert sorted(two_class) == [0, 1]
    assert class_direction_similarity(same[0], two_class) > 0.7
    assert class_direction_similarity(same[0], {0: same[0][0]}) is None
    assert class_direction_similarity(same[0], None) is None


@pytest.mark.unit
@pytest.mark.interp
def test_binary_direction_similarity_is_measured_in_input_space() -> None:
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 300)
    X = rng.normal(size=(600, 6))
    X[:, 0] += 2.0 * y
    X[:, 1] += 2.0 * y
    X = X.astype(np.float32)
    rescaled = X.copy()
    rescaled[:, 1] *= 10.0

    base = _fit_class_directions(X, y)
    stretched = _fit_class_directions(rescaled, y)

    # Each probe is the same in its own StandardScaler space (old value: about 1.0).
    # In residual space the second probe reads dimension 1 ten times more weakly:
    # cos((1, 1), (1, 0.1)) = 0.774.
    assert class_direction_similarity(base, base) == pytest.approx(1.0)
    assert class_direction_similarity(base, stretched) == pytest.approx(0.774, abs=0.06)
    flipped = {0: base[1], 1: base[0]}
    assert class_direction_similarity(base, flipped) == pytest.approx(-1.0)


@pytest.mark.unit
@pytest.mark.interp
def test_transfer_probe_reports_multiclass_direction_similarity_per_cohort_pair() -> None:
    examples: list[Example] = []
    rows: dict[str, list[list[float]]] = {}
    for cohort, seed, axes in (("a", 1, (0, 1, 2)), ("b", 2, (0, 1, 2)), ("c", 3, (6, 7, 8))):
        X, y = _class_cohort(seed, axes)
        for index, (vector, label) in enumerate(zip(X, y)):
            key = f"{cohort}_{index}"
            examples.append(
                Example(key=key, prompt="unused", labels={"cls": f"class_{label}", "cohort": cohort}, cases={"case": key})
            )
            rows[key] = [vector.tolist()]
    dataset = Dataset.from_examples(examples)

    result = run_transfer_probe(
        TransferProbeSpec(
            feature=feature_ref_from_payload(residual_feature_payload(rows=rows)),
            labels=dataset.labels("cls"),
            group_by=dataset.cases("case"),
            cohort_by=dataset.labels("cohort"),
            cohort_values=("a", "b", "c"),
            metrics=("balanced_accuracy",),
            compare_within_baseline=False,
        )
    )

    # Same field name and shape as before: {"<left>_vs_<right>": float | None}.
    similarity = result.payload["layers"][0]["direction_similarity"]
    assert sorted(similarity) == ["a_vs_b", "a_vs_c", "b_vs_c"]
    assert similarity["a_vs_b"] > 0.7
    assert abs(similarity["a_vs_c"]) < 0.4
    assert abs(similarity["b_vs_c"]) < 0.4


class _RowsArtifact:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows

    def result(self) -> dict[str, object]:
        return {"rows": list(self._rows)}


class _RecordingEvaluator:
    local_python_sources: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.seen: list[str] = []

    def build(self, payload: dict[str, object]) -> dict[str, object]:
        self.seen.append(str(payload["example"]["key"]))  # type: ignore[index]
        return {"metrics": {"changed": payload["baseline"]["generated_text"] != payload["variants"]["main"]["generated_text"]}}  # type: ignore[index]


@pytest.mark.unit
def test_patch_comparison_does_not_score_a_skipped_variant_row() -> None:
    evaluator = _RecordingEvaluator()
    baseline = _RowsArtifact(
        [
            {"example_key": "a", "example": {"key": "a"}, "generated_text": "x"},
            {"example_key": "b", "example": {"key": "b"}, "generated_text": "x"},
        ]
    )
    variant = _RowsArtifact(
        [
            {"example_key": "a", "example": {"key": "a"}, "status": "ok", "generated_text": "y"},
            # An engine row whose patch was not applied. It must not count as "no effect".
            {
                "example_key": "b",
                "example": {"key": "b"},
                "status": "skipped",
                "skip_reason": "patch was not applied at every write layer: layer 4: skipped (no_selected_components)",
            },
        ]
    )

    result = run_patch_comparison(
        PatchComparisonSpec(baseline=baseline, variants={"main": variant}, row_evaluator=evaluator)
    )

    rows = {row["example_key"]: row for row in result.payload["rows"]}
    assert evaluator.seen == ["a"]
    assert rows["a"]["status"] == "ok"
    assert rows["b"]["status"] == "skipped"
    assert rows["b"]["skip_reason"].startswith("arm_not_ok:main:patch was not applied")
    summary = result.payload["summary"]
    assert (summary["example_count"], summary["compared_count"], summary["skipped_count"]) == (2, 1, 1)
    assert summary["metrics"]["changed"]["value"] == pytest.approx(1.0)
