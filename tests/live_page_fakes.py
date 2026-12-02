import live_asr

FAKE_INPUT = {
    live_asr.DEV_KEY_ID: 0,
    live_asr.DEV_KEY_NAME: "pipewire",
    live_asr.DEV_KEY_CHANNELS: 2,
    live_asr.DEV_KEY_SAMPLE_RATE: 48000.0,
    live_asr.DEV_KEY_HOSTAPI: "ALSA",
    live_asr.DEV_KEY_IS_SHARED: True,
    live_asr.DEV_KEY_IS_RAW_HW: False,
}


def fake_audio_input(monkeypatch):
    monkeypatch.setattr(live_asr, "SOUNDDEVICE_OK", True)
    monkeypatch.setattr(live_asr, "get_input_devices", lambda: [dict(FAKE_INPUT)])
