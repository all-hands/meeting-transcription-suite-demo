import importlib.util

import numpy as np

import asr_catalog
import audio_quality as aq
import display_formats as df
from model_catalog import CLI_BACKEND_MODULES, CLI_BACKENDS

SR = 16_000


def test_installed_backends_follows_importability_in_menu_order():
    expected = [b for b in CLI_BACKENDS
                if importlib.util.find_spec(CLI_BACKEND_MODULES[b]) is not None]
    assert asr_catalog.installed_backends() == expected


def test_installed_backends_filters_a_custom_menu_and_hides_missing_packages(monkeypatch):
    monkeypatch.setitem(CLI_BACKEND_MODULES, "ghost", "no_such_pkg_xyz")
    assert asr_catalog.installed_backends(("ghost",)) == []
    mixed = asr_catalog.installed_backends(("ghost", "faster_whisper"))
    assert "ghost" not in mixed


def test_faster_whisper_leads_the_backend_menu():
    assert CLI_BACKENDS[0] == "faster_whisper"


def _tone(seconds, amp, hz=220):
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def test_noise_profile_quiet_prefix_has_no_speech():
    rng = np.random.default_rng(0)
    quiet = (0.001 * rng.standard_normal(SR * 2)).astype(np.float32)
    assert aq.noise_profile_has_speech(quiet, SR) is False


def test_noise_profile_detects_conversation_in_the_prefix():
    rng = np.random.default_rng(0)
    floor = (0.001 * rng.standard_normal(SR)).astype(np.float32)
    prefix = np.concatenate([floor, _tone(1.0, 0.3)])
    assert aq.noise_profile_has_speech(prefix, SR) is True


def test_noise_profile_empty_prefix_is_quiet_and_explicit_floor_is_honoured():
    assert aq.noise_profile_has_speech(np.zeros(0, dtype=np.float32), SR) is False
    steady = _tone(1.0, 0.05)
    assert aq.noise_profile_has_speech(steady, SR) is False
    assert aq.noise_profile_has_speech(steady, SR, noise_floor_db=-80.0) is True


def test_display_formats_spellings():
    assert df.fmt_duration(42.34) == "42.3 s"
    assert df.fmt_duration(180) == "3.0 min"
    assert df.fmt_position(12.4) == "12 s"
    assert df.fmt_position(12, 30) == "12–30 s"
    assert df.fmt_gb(6.0) == "6 GB"
    assert df.fmt_gb_range(4, 8) == "4–8 GB"
    assert df.fmt_dbfs(-3.14) == "-3.1 dBFS"
    assert df.fmt_db(17.6) == "18 dB"
    assert df.fmt_hz(50.2) == "50 Hz"
    assert df.fmt_pct(0.256) == "26%"
    assert df.fmt_score(7.25) == "7.2"


def test_peak_band_text_matches_the_constants():
    assert df.fmt_peak_band() == "-6 to -1 dBFS"
    assert (df.PEAK_GOOD_LO, df.PEAK_GOOD_HI) == df.PEAK_GOOD
