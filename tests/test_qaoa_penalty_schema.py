"""PenaltyAnalysis result schema: current names, legacy names (lower_bound / candidate) and the
conversion between them, for both the toy and the real matrix."""

import json

import pytest

from atsp.core import PHNOM_PENH_MATRIX_PATH, RESULTS_DIR, TOY_MATRIX_PATH, load_matrix
from atsp.qaoa.penalty import LEGACY_FIELD_NAMES, PenaltyAnalysis, analyze_penalty


@pytest.fixture(scope="module", params=["toy", "real"])
def analysis(request):
    path = TOY_MATRIX_PATH if request.param == "toy" else PHNOM_PENH_MATRIX_PATH
    return analyze_penalty(load_matrix(path))


def test_to_dict_has_current_names_and_legacy_aliases(analysis):
    data = analysis.to_dict()
    assert (
        data["penalty_weight_bound"]
        == data["lower_bound"]
        == analysis.penalty_weight_bound
    )
    assert (
        data["suggested_penalty_weight"]
        == data["candidate"]
        == analysis.suggested_penalty_weight
    )
    plain = analysis.to_dict(legacy_aliases=False)
    assert set(LEGACY_FIELD_NAMES).isdisjoint(plain)
    json.dumps(data)


@pytest.mark.parametrize("legacy_aliases", [True, False])
def test_round_trip(analysis, legacy_aliases):
    data = json.loads(json.dumps(analysis.to_dict(legacy_aliases=legacy_aliases)))
    assert PenaltyAnalysis.from_dict(data) == analysis


def test_reads_legacy_only_names(analysis):
    data = analysis.to_dict(legacy_aliases=False)
    for legacy, current in LEGACY_FIELD_NAMES.items():
        data[legacy] = data.pop(current)
    assert PenaltyAnalysis.from_dict(data) == analysis


def test_reads_the_historical_file():
    data = json.loads(
        (RESULTS_DIR / "qaoa_real" / "penalty_analysis.json").read_text(
            encoding="utf-8"
        )
    )
    assert {"lower_bound", "candidate"} <= set(data["analysis"])  # schema 1, unchanged
    loaded = PenaltyAnalysis.from_dict(data["analysis"])
    assert loaded.penalty_weight_bound == pytest.approx(29.4115)
    assert loaded.suggested_penalty_weight == pytest.approx(36.764375)
    assert loaded == analyze_penalty(load_matrix(PHNOM_PENH_MATRIX_PATH))


def test_contradicting_names_are_rejected(analysis):
    data = analysis.to_dict()
    data["candidate"] = data["suggested_penalty_weight"] + 1
    with pytest.raises(ValueError, match="contradicts"):
        PenaltyAnalysis.from_dict(data)


def test_missing_field_is_rejected(analysis):
    data = analysis.to_dict(legacy_aliases=False)
    del data["suggested_penalty_weight"]
    with pytest.raises(ValueError, match="missing"):
        PenaltyAnalysis.from_dict(data)


def test_legacy_attributes_warn_and_return_the_same_values(analysis):
    with pytest.deprecated_call():
        assert analysis.lower_bound == analysis.penalty_weight_bound
    with pytest.deprecated_call():
        assert analysis.candidate == analysis.suggested_penalty_weight
