import itertools
import json
from pathlib import Path

import processing as P
from processing import STEP_DEFAULTS, TranscribeSpec

GOLDEN = Path(__file__).resolve().parent / "golden" / "to_argv_golden.json"

STEP_ORDER = [P.STEP_HP, P.STEP_NORM, P.STEP_COMP, P.STEP_GATE, P.STEP_NR]

AXES = [
    (P.STEP_HP, P.AXIS_CUTOFF_HZ, 123.6),
    (P.STEP_NORM, P.AXIS_TARGET_DB, -18.5),
    (P.STEP_COMP, P.AXIS_RATIO, 4.5),
    (P.STEP_COMP, P.AXIS_THRESHOLD_DB, -22.0),
    (P.STEP_COMP, P.AXIS_ATTACK_MS, 12.0),
    (P.STEP_COMP, P.AXIS_RELEASE_MS, 150.0),
    (P.STEP_GATE, P.AXIS_THRESHOLD_DB, -45.0),
    (P.STEP_GATE, P.AXIS_HOLD_MS, 80.0),
    (P.STEP_GATE, P.AXIS_REDUCTION_DB, 9.0),
    (P.STEP_NR, P.AXIS_PROP_DECREASE, 0.6),
    (P.STEP_NR, P.AXIS_NOISE_PROFILE_SEC, 1.5),
]


def _subsets():
    for n in range(len(STEP_ORDER) + 1):
        yield from itertools.combinations(STEP_ORDER, n)


def _tuned_params() -> dict:
    params: dict = {}
    for step, axis, value in AXES:
        params.setdefault(step, {})[axis] = value
    return params


def _default_params() -> dict:
    return {step: dict(axes) for step, axes in STEP_DEFAULTS.items()}


def _none_params() -> dict:
    return {step: {axis: None for axis in axes} for step, axes in STEP_DEFAULTS.items()}


def build_cases() -> dict[str, TranscribeSpec]:
    cases: dict[str, TranscribeSpec] = {}
    for chain in _subsets():
        label = "+".join(chain) or "none"
        cases[f"empty-params/{label}"] = TranscribeSpec("m.wav", steps=list(chain))
        cases[f"tuned/{label}"] = TranscribeSpec(
            "m.wav", steps=list(chain), params=_tuned_params())
    everything = list(STEP_ORDER)
    for label, steps in (("all", everything), ("none", [])):
        cases[f"explicit-default/{label}"] = TranscribeSpec(
            "m.wav", steps=list(steps), params=_default_params())
        cases[f"none-values/{label}"] = TranscribeSpec(
            "m.wav", steps=list(steps), params=_none_params())
    for step, axis, value in AXES:
        cases[f"single/{step}.{axis}/on"] = TranscribeSpec(
            "m.wav", steps=list(everything), params={step: {axis: value}})
        off = [s for s in everything if s != step]
        cases[f"single/{step}.{axis}/off"] = TranscribeSpec(
            "m.wav", steps=off, params={step: {axis: value}})
    cases["speakers-fixed"] = TranscribeSpec(
        "m.wav", steps=list(everything), params=_tuned_params(),
        hf_token="tok", num_speakers=3, language="fr", max_duration=600.0,
        output_path="out.txt", estimate=True,
        vad_min_dur_on=0.2, vad_min_dur_off=0.1,
        clust_threshold=0.6, min_cluster_size=10)
    cases["speakers-range"] = TranscribeSpec(
        "m.wav", steps=[P.STEP_NR], hf_token="tok",
        min_speakers=1, max_speakers=4, max_duration=0.0)
    cases["no-diarize"] = TranscribeSpec(
        "m.wav", steps=list(everything), params=_tuned_params(),
        hf_token="tok", no_diarize=True, vad_min_dur_on=0.2,
        clust_threshold=0.6, min_cluster_size=10)
    return cases


def argv_tail(spec: TranscribeSpec) -> list[str]:
    return spec.to_argv()[3:]


def test_to_argv_matches_tip_golden():
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    got = {name: argv_tail(spec) for name, spec in build_cases().items()}
    assert got.keys() == golden.keys()
    mismatched = [name for name in golden if got[name] != golden[name]]
    assert not mismatched, f"argv drifted for {len(mismatched)} case(s): {mismatched[:5]}"


def test_polarity_spot_checks():
    off_hp = argv_tail(TranscribeSpec("m.wav", steps=[P.STEP_NORM]))
    assert "--no-highpass" in off_hp and "--no-normalize" not in off_hp
    on_comp = argv_tail(TranscribeSpec("m.wav", steps=[P.STEP_COMP]))
    assert "--compress" in on_comp and "--noise-gate" not in on_comp
    assert "--no-highpass" in on_comp
    tuned_hp = argv_tail(TranscribeSpec(
        "m.wav", steps=[P.STEP_HP], params={P.STEP_HP: {P.AXIS_CUTOFF_HZ: 123.6}}))
    assert tuned_hp[tuned_hp.index("--hp-cutoff") + 1] == "124"
    default_hp = argv_tail(TranscribeSpec(
        "m.wav", steps=[P.STEP_HP], params={P.STEP_HP: {P.AXIS_CUTOFF_HZ: 80.0}}))
    assert "--hp-cutoff" not in default_hp
