import pytest

from grid_search import GS_AXIS_SEP, is_axis_column, split_axis
from grid_ranking import results_dataframe


def test_separator_is_the_dot():
    assert GS_AXIS_SEP == "."


@pytest.mark.parametrize("name", [
    "highpass.cutoff_hz",
    "compress.ratio",
    "noise_reduce.prop_decrease",
])
def test_axis_names_are_detected(name):
    assert is_axis_column(name) is True


@pytest.mark.parametrize("name", [
    "rank",
    "score",
    "audio_score",
    "ts_score",
    "word_count",
    "confidence",
    "snr_db",
    "peak_db",
    "clipping_samples",
    "verdict",
    "",
])
def test_fixed_projection_columns_are_not_axes(name):
    assert is_axis_column(name) is False


def test_split_returns_step_and_param():
    assert split_axis("highpass.cutoff_hz") == ("highpass", "cutoff_hz")


def test_split_cuts_once_on_the_first_separator():
    assert split_axis("a.b.c") == ("a", "b.c")


def test_split_without_separator_raises_like_the_old_unpack():
    with pytest.raises(ValueError):
        split_axis("rank")


def test_projection_axis_columns_are_exactly_the_dotted_ones():
    res = {
        "score": 80.0,
        "metrics": {"snr_db": 20.0, "peak_db": -3.0, "clipping_samples": 0},
        "params": {"highpass": {"cutoff_hz": 90.0}},
        "combo_labels": {"highpass.cutoff_hz": 90.0},
        "sampled": False,
    }
    df = results_dataframe([res])
    axis_cols = [c for c in df.columns if is_axis_column(c)]
    assert axis_cols == ["highpass.cutoff_hz"]
