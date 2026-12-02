from __future__ import annotations


def fmt_duration(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds < 90 else f"{seconds / 60:.1f} min"

def fmt_position(v: float, hi: float | None = None) -> str:
    if hi is None:
        return f"{v:.0f} s"
    return f"{v:.0f}–{hi:.0f} s"

def fmt_gb(v: float) -> str:
    return f"{v:g} GB"


def fmt_gb_range(lo: float, hi: float) -> str:
    return f"{lo:g}–{hi:g} GB"


PEAK_GOOD = (-6.0, -1.0)
PEAK_GOOD_LO = PEAK_GOOD[0]
PEAK_GOOD_HI = PEAK_GOOD[1]


def fmt_dbfs(v: float) -> str:
    return f"{v:.1f} dBFS"


def fmt_db(v: float) -> str:
    return f"{v:.0f} dB"

def fmt_hz(v: float) -> str:
    return f"{v:.0f} Hz"

def fmt_pct(v: float) -> str:
    return f"{v:.0%}"

def fmt_score(v: float) -> str:
    return f"{v:.1f}"

def fmt_peak_band() -> str:
    return f"{PEAK_GOOD[0]:.0f} to {PEAK_GOOD[1]:.0f} dBFS"

def exc_str(exc: BaseException, *, bold_name: bool = False) -> str:
    name = type(exc).__name__
    return f"**{name}**: {exc}" if bold_name else f"{name}: {exc}"
