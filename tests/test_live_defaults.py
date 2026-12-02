import ast
from pathlib import Path

PAGE = Path(__file__).resolve().parent.parent / "pages" / "10_Live_Transcription.py"


def _widget_kwargs(func: str, label: str) -> dict:
    tree = ast.parse(PAGE.read_text())
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == func and node.args
                and isinstance(node.args[0], ast.Constant) and node.args[0].value == label):
            return {k.arg: k.value for k in node.keywords}
    raise AssertionError(f"st.{func}({label!r}) not found")


def test_vad_checkbox_defaults_to_the_engine_constant():
    kw = _widget_kwargs("checkbox", "VAD filter")
    assert isinstance(kw["value"], ast.Name) and kw["value"].id == "DEFAULT_VAD_FILTER"


def test_chunk_slider_bounds_come_from_the_engine():
    kw = _widget_kwargs("slider", "Chunk duration (seconds)")
    assert kw["min_value"].id == "MIN_CHUNK_DURATION"
    assert kw["value"].id == "DEFAULT_CHUNK_DURATION"
