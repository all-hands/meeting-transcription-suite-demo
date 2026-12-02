from __future__ import annotations

import numpy as np

from audio_quality import CLIP_SAMPLE_THRESHOLD
from live_asr import (DEV_KEY_CHANNELS, MIC_SILENT_PEAK, MIC_SILENT_RMS,
                      device_by_id, device_name)
from result_render import CELL_KEY_HELP, CELL_KEY_LABEL, CELL_KEY_VALUE

MT_KEY_ITEMS           = "items"
MT_KEY_BEST_CH         = "best_ch"
MT_KEY_ALL_SILENT      = "all_silent"
MT_KEY_SILENT_MSG      = "silent_msg"
MT_KEY_HINT            = "hint"
MT_KEY_FALLBACK_WARN   = "fallback_warning"

_VERDICT_SILENT = "🔇 silent"
_VERDICT_CLIP = "⚠️ clip"
_VERDICT_SIGNAL = "✅ signal"

_AGGREGATE_WALKTHROUGH = (
    "🔇 All channels silent. **`{used_name}`** advertises "
    "**{full_max_channels} input channels** — that's a "
    "PipeWire/JACK *virtual aggregate*, not real hardware. None "
    "of the slots have audio routed to them.\n\n"
    "**Fix it like this:**\n\n"
    "1. Open `pavucontrol` (`sudo apt install pavucontrol` if missing).\n"
    "2. **Configuration** tab → make sure your **audio interface** is set "
    "to a profile that includes input (e.g. *Pro Audio* or *Analog Stereo Duplex*).\n"
    "3. **Input Devices** tab → select your audio interface, **unmute it**, "
    "raise its level, and click the green ✓ to mark it as default.\n"
    "4. Back here, click **Test mic** again. If still silent, in "
    "the device dropdown above pick the 🔒 raw `hw:` entry of "
    "your audio interface — it'll auto-fall-back through pulse/pipewire if locked."
)

_SILENT_CHECKLIST = (
    "🔇 All channels are silent. The device is opening but no audio "
    "is reaching it. Check:\n"
    "1. Mic is plugged into an input.\n"
    "2. Phantom power is on if you're using a condenser.\n"
    "3. Gain knob on the interface is up (and not at minimum).\n"
    "4. The right device is selected as the OS default input "
    "(open your sound settings or `pavucontrol`).\n"
    "5. The mic itself isn't muted in the OS sound panel."
)


def analyze_test_sample(
    audio_2d: np.ndarray,
    *,
    used_device_id,
    selected_device_id,
    devices: list[dict],
) -> dict:
    n_channels = audio_2d.shape[1]
    per_ch_peak = [float(np.max(np.abs(audio_2d[:, c]))) for c in range(n_channels)]
    per_ch_rms = [float(np.sqrt(np.mean(audio_2d[:, c] ** 2))) for c in range(n_channels)]
    best_ch = int(np.argmax(per_ch_rms))

    items = []
    for c in range(n_channels):
        verdict_ch = (
            _VERDICT_SILENT if per_ch_peak[c] < MIC_SILENT_PEAK
            else _VERDICT_CLIP if per_ch_peak[c] > CLIP_SAMPLE_THRESHOLD
            else _VERDICT_SIGNAL
        )
        items.append({
            CELL_KEY_LABEL: f"ch {c + 1}" + (" ⭐" if c == best_ch and per_ch_rms[c] >= MIC_SILENT_RMS else ""),
            CELL_KEY_VALUE: f"peak {per_ch_peak[c]:.3f}",
            CELL_KEY_HELP: f"RMS {per_ch_rms[c]:.3f} · {verdict_ch}",
        })

    all_silent = max(per_ch_rms) < MIC_SILENT_RMS
    silent_msg = None
    if all_silent:
        dev = device_by_id(devices, used_device_id)
        full_max_channels = (dev or {}).get(DEV_KEY_CHANNELS, n_channels)
        if full_max_channels > 4:
            silent_msg = _AGGREGATE_WALKTHROUGH.format(
                used_name=device_name(devices, used_device_id),
                full_max_channels=full_max_channels,
            )
        else:
            silent_msg = _SILENT_CHECKLIST

    hint = None
    if (not all_silent and n_channels > 1
            and per_ch_rms[0] < MIC_SILENT_RMS and per_ch_rms[best_ch] >= MIC_SILENT_RMS):
        hint = (
            f"💡 Channel 1 is silent but channel {best_ch + 1} has signal. "
            f"Set **Mic input channel** below to **{best_ch + 1}** so live "
            f"recording captures the right input."
        )

    fallback_warning = None
    if used_device_id != selected_device_id:
        used_name = device_name(devices, used_device_id)
        fallback_warning = (
            f"⚠️ Selected device was unavailable. Test ran on shared fallback "
            f"**{used_name}** instead. If this is the wrong device (e.g. it "
            f"recorded your built-in laptop mic instead of your audio interface), set "
            f"your audio interface as the system default in your OS sound settings, "
            f"then pick the `pulse` / `pipewire` entry above."
        )

    return {
        MT_KEY_ITEMS: items,
        MT_KEY_BEST_CH: best_ch,
        MT_KEY_ALL_SILENT: all_silent,
        MT_KEY_SILENT_MSG: silent_msg,
        MT_KEY_HINT: hint,
        MT_KEY_FALLBACK_WARN: fallback_warning,
    }
