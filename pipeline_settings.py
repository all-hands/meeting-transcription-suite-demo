from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace

import streamlit as st

from processing import (AXIS_ATTACK_MS, AXIS_CUTOFF_HZ, AXIS_HOLD_MS,
                        AXIS_NOISE_PROFILE_SEC, AXIS_PROP_DECREASE,
                        AXIS_RATIO, AXIS_RELEASE_MS, AXIS_TARGET_DB,
                        AXIS_THRESHOLD_DB, PRESETS,
                        STEP_COMP, STEP_DEFAULTS, STEP_GATE, STEP_HP,
                        STEP_NORM, STEP_NR, preset_for_steps)
from grid_search import REFINE_PARAM_BOUNDS

SESSION_KEY = "pipeline_settings"

DEFAULT_PRESET = preset_for_steps([STEP_HP, STEP_NORM])

DEFAULT_PARAMS: dict[str, dict] = STEP_DEFAULTS

SAMPLE_MIN_S = 5.0
SAMPLE_MAX_S = 120.0
SAMPLE_DEFAULT_START_S = 10.0
SAMPLE_DEFAULT_DURATION_S = 30.0
SAMPLE_STEP_S = 5.0
SAMPLE_START_MAX_FALLBACK_S = 600.0
SAMPLE_START_KEY = "sample_start"
SAMPLE_DURATION_KEY = "sample_duration"

KEY_HP_CUTOFF = "hp_cutoff"
KEY_NORM_TARGET_DB = "norm_target_db"
KEY_COMP_THRESHOLD = "comp_threshold"
KEY_COMP_RATIO = "comp_ratio"
KEY_COMP_ATTACK = "comp_attack"
KEY_COMP_RELEASE = "comp_release"
KEY_GATE_THRESHOLD = "gate_threshold"
KEY_GATE_HOLD = "gate_hold"
KEY_NR_STRENGTH = "nr_strength"
KEY_NR_PROFILE = "nr_profile"

SCALARS: dict[str, tuple[str, str]] = {
    KEY_HP_CUTOFF:      (STEP_HP, AXIS_CUTOFF_HZ),
    KEY_NORM_TARGET_DB: (STEP_NORM, AXIS_TARGET_DB),
    KEY_COMP_THRESHOLD: (STEP_COMP, AXIS_THRESHOLD_DB),
    KEY_COMP_RATIO:     (STEP_COMP, AXIS_RATIO),
    KEY_COMP_ATTACK:    (STEP_COMP, AXIS_ATTACK_MS),
    KEY_COMP_RELEASE:   (STEP_COMP, AXIS_RELEASE_MS),
    KEY_GATE_THRESHOLD: (STEP_GATE, AXIS_THRESHOLD_DB),
    KEY_GATE_HOLD:      (STEP_GATE, AXIS_HOLD_MS),
    KEY_NR_STRENGTH:    (STEP_NR, AXIS_PROP_DECREASE),
    KEY_NR_PROFILE:     (STEP_NR, AXIS_NOISE_PROFILE_SEC),
}


def scalar_default(key: str) -> float:
    step, axis = SCALARS[key]
    return STEP_DEFAULTS[step][axis]

SLIDER_BOUNDS: dict[str, tuple[float, float, float]] = {
    KEY_NR_PROFILE: (0.1, 2.0, 0.1),
    KEY_COMP_ATTACK: (1, 200, 1),
    KEY_COMP_RELEASE: (50, 500, 1),
    KEY_GATE_HOLD: (0, 500, 1),
}
_SLIDER_STEP: dict[str, float] = {
    KEY_HP_CUTOFF: 1, KEY_NORM_TARGET_DB: 0.5, KEY_COMP_THRESHOLD: 1,
    KEY_COMP_RATIO: 0.5, KEY_GATE_THRESHOLD: 1, KEY_NR_STRENGTH: 0.05,
}
for _key, (_step, _axis) in SCALARS.items():
    if _key in _SLIDER_STEP and (_step, _axis) in REFINE_PARAM_BOUNDS:
        _lo, _hi = REFINE_PARAM_BOUNDS[(_step, _axis)]
        SLIDER_BOUNDS[_key] = (_lo, _hi, _SLIDER_STEP[_key])


def scalar_slider(key: str, label: str, *, cast: type = float,
                  help: str | None = None, use_session: bool = True):
    lo, hi, stp = SLIDER_BOUNDS[key]
    if cast is int:
        lo, hi, stp = int(lo), int(hi), int(stp)
    default = st.session_state.get(key) if use_session else None
    if default is None:
        default = scalar_default(key)
    return st.slider(label, lo, hi, cast(default), step=stp, help=help)


@dataclass
class PipelineSettings:
    preset: str = DEFAULT_PRESET
    steps: list[str] = field(default_factory=list)
    params: dict[str, dict] = field(default_factory=lambda: deepcopy(DEFAULT_PARAMS))

    @classmethod
    def load(cls) -> "PipelineSettings":
        stored = st.session_state.get(SESSION_KEY)
        if isinstance(stored, cls):
            return stored
        return cls(steps=list(PRESETS.get(DEFAULT_PRESET, [])))

    def save(self) -> None:
        st.session_state[SESSION_KEY] = self

    def with_params(self, params: dict[str, dict]) -> "PipelineSettings":
        return replace(self, params=params)

    def with_preset(self, preset: str) -> "PipelineSettings":
        return replace(self, preset=preset, steps=list(PRESETS.get(preset, [])))

    def merged_params(self) -> dict[str, dict]:
        return {
            step: {**defaults, **self.params.get(step, {})}
            for step, defaults in DEFAULT_PARAMS.items()
        }

    def scalars(self) -> dict[str, float]:
        p = self.merged_params()
        return {k: p[step][axis] for k, (step, axis) in SCALARS.items()}

    def apply_scalars_to_session(self) -> None:
        for k, v in self.scalars().items():
            st.session_state[k] = v
