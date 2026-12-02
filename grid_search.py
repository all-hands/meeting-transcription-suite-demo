from __future__ import annotations

import numpy as np

from audio_quality import (METRIC_AUTO_GATE_THRESHOLD, METRIC_ERROR,
                           compute_metrics, score_preset)
from display_formats import exc_str
from processing import (AXIS_CUTOFF_HZ, AXIS_PROP_DECREASE, AXIS_RATIO,
                        AXIS_REDUCTION_DB, AXIS_TARGET_DB, AXIS_THRESHOLD_DB,
                        STEP_COMP, STEP_DEFAULTS, STEP_GATE, STEP_HP,
                        STEP_LABEL, STEP_NORM, STEP_NR,
                        apply_chain_with_noise_prefix)

GS_KEY_SCORE        = "score"
GS_KEY_METRICS      = "metrics"
GS_KEY_PARAMS       = "params"
GS_KEY_COMBO_LABELS = "combo_labels"
GS_KEY_SAMPLED      = "sampled"
GS_AXIS_SEP = "."


def is_axis_column(name: str) -> bool:
    return GS_AXIS_SEP in name


def split_axis(name: str) -> tuple[str, str]:
    step, param = name.split(GS_AXIS_SEP, 1)
    return step, param


def get_param_grids(analysis: dict | None = None) -> dict:
    auto_gate = analysis[METRIC_AUTO_GATE_THRESHOLD] if analysis else STEP_DEFAULTS[STEP_GATE][AXIS_THRESHOLD_DB]

    return {
        STEP_HP: {
            AXIS_CUTOFF_HZ: [60.0, 80.0, 100.0, 120.0, 160.0],
        },
        STEP_NORM: {
            AXIS_TARGET_DB: [-6.0, -3.0, -1.0],
        },
        STEP_COMP: {
            AXIS_THRESHOLD_DB: [-30.0, -20.0, -12.0],
            AXIS_RATIO:        [2.0, 3.0, 4.0, 6.0],
        },
        STEP_GATE: {
            AXIS_THRESHOLD_DB: sorted({
                auto_gate - 8.0,
                auto_gate - 4.0,
                auto_gate,
                auto_gate + 4.0,
                auto_gate + 8.0,
            }),
            AXIS_REDUCTION_DB: [20.0, 30.0, 40.0],
        },
        STEP_NR: {
            AXIS_PROP_DECREASE: [0.40, 0.55, 0.70, 0.85, 0.95],
        },
    }


REFINE_PARAM_BOUNDS: dict[tuple, tuple] = {
    (STEP_HP,   AXIS_CUTOFF_HZ):    (40.0,   500.0),
    (STEP_NORM, AXIS_TARGET_DB):    (-12.0,  -0.5),
    (STEP_GATE, AXIS_THRESHOLD_DB): (-65.0,  -10.0),
    (STEP_GATE, AXIS_REDUCTION_DB): ( 5.0,    65.0),
    (STEP_NR,   AXIS_PROP_DECREASE): (0.05,    0.99),
    (STEP_COMP, AXIS_THRESHOLD_DB): (-40.0,   -6.0),
    (STEP_COMP, AXIS_RATIO):        ( 1.5,    20.0),
}


REFINE_PARAM_N_NEIGHBORS = "n_neighbors"

def refine_param_grids(
    top_result: dict,
    current_grids: dict,
    n_neighbors: int = 2,
) -> dict:
    refined: dict = {}
    top_params = top_result.get(GS_KEY_PARAMS, {})

    for step, grid in current_grids.items():
        refined[step] = {}
        step_top = top_params.get(step, {})

        for param, values in grid.items():
            center = step_top.get(param)
            sorted_vals = sorted(float(v) for v in values)

            if center is None or len(sorted_vals) <= 1:
                refined[step][param] = sorted_vals
                continue

            center = float(center)
            gaps = [sorted_vals[i + 1] - sorted_vals[i] for i in range(len(sorted_vals) - 1)]
            orig_step = min(gaps)
            new_step  = orig_step / 2.0

            lo, hi = REFINE_PARAM_BOUNDS.get((step, param), (sorted_vals[0], sorted_vals[-1]))

            candidates = sorted({
                float(np.clip(center + i * new_step, lo, hi))
                for i in range(-n_neighbors, n_neighbors + 1)
            })
            if center not in candidates:
                candidates = sorted(set(candidates) | {center})

            refined[step][param] = candidates

    return refined


def estimate_grid_size(steps: list[str], param_grids: dict) -> int:
    total = 1
    for step in steps:
        if step in param_grids:
            for values in param_grids[step].values():
                total *= len(values)
    return total


def grid_search_preset(
    audio_raw: np.ndarray,
    noise_prefix: np.ndarray,
    sr: int,
    steps: list[str],
    param_grids: dict,
    max_combinations: int = 120,
    progress_callback=None,
    seed: int | None = None,
) -> list[dict]:
    import itertools
    import random as _random

    axes: dict[str, list] = {}
    for step in steps:
        if step in param_grids:
            for param, values in param_grids[step].items():
                axes[f"{step}{GS_AXIS_SEP}{param}"] = list(values)

    if not axes:
        return []

    keys = list(axes.keys())
    all_combos = list(itertools.product(*[axes[k] for k in keys]))

    sampled = len(all_combos) > max_combinations
    if sampled:
        all_combos = _random.Random(seed).sample(all_combos, max_combinations)

    results: list[dict] = []
    total = len(all_combos)

    for i, combo in enumerate(all_combos):
        p: dict = {}
        for key, val in zip(keys, combo):
            step, param = split_axis(key)
            p.setdefault(step, {})
            p[step][param] = float(val)

        try:
            processed = apply_chain_with_noise_prefix(
                audio_raw.copy(), noise_prefix, sr, steps, p
            )
            m = compute_metrics(processed, sr)
            score = score_preset(m)
            results.append({
                GS_KEY_SCORE:  score,
                GS_KEY_METRICS: m,
                GS_KEY_PARAMS: p,
                GS_KEY_COMBO_LABELS: {k: v for k, v in zip(keys, combo)},
                GS_KEY_SAMPLED: sampled,
            })
        except Exception as exc:
            results.append({
                GS_KEY_SCORE:  float("-inf"),
                GS_KEY_METRICS:  {METRIC_ERROR: exc_str(exc)},
                GS_KEY_PARAMS: p,
                GS_KEY_COMBO_LABELS: {k: v for k, v in zip(keys, combo)},
                GS_KEY_SAMPLED: sampled,
            })

        if progress_callback:
            progress_callback(i + 1, total)

    results.sort(key=lambda x: x[GS_KEY_SCORE], reverse=True)
    return results


def format_combo_params(combo_labels: dict) -> str:
    parts = []
    for key, val in combo_labels.items():
        step, param = split_axis(key)
        label = STEP_LABEL.get(step, step)
        abbrev = {
            AXIS_CUTOFF_HZ: "cutoff",
            AXIS_TARGET_DB: "target",
            AXIS_THRESHOLD_DB: "thresh",
            AXIS_RATIO: "ratio",
            AXIS_PROP_DECREASE: "strength",
        }.get(param, param)
        parts.append(f"{label}.{abbrev}={val:.2g}")
    return "  |  ".join(parts)
