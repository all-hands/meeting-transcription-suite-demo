import shlex

from model_catalog import CLI_FLAG_MIN_SPEAKERS, CLI_FLAG_NUM_SPEAKERS
from processing import ENV_HF_TOKEN, TranscribeSpec

TOKEN = "hf_SECRET_token_123"


def test_default_backend_is_faster_whisper():
    spec = TranscribeSpec("meeting.wav")
    assert spec.backend == "faster_whisper"
    argv = spec.to_argv()
    assert argv[argv.index("-b") + 1] == "faster_whisper"
    assert "meeting.wav" in argv


def test_token_never_on_argv_but_in_child_env():
    spec = TranscribeSpec("m.wav", hf_token=TOKEN)
    assert not any(TOKEN in tok for tok in spec.to_argv())
    assert "--hf-token" not in spec.to_argv()
    assert spec.child_env() == {ENV_HF_TOKEN: TOKEN}
    assert "--diar-backend" in spec.to_argv()


def test_display_masks_the_token_and_matches_argv():
    spec = TranscribeSpec("my meeting.wav", hf_token=TOKEN)
    shown = spec.to_display()
    assert TOKEN not in shown
    assert f"{ENV_HF_TOKEN}=<your token>" in shown
    masked, _, rest = shown.partition("<your token>")
    assert masked == f"{ENV_HF_TOKEN}="
    assert shlex.split(rest.replace("\\\n", " ")) == spec.to_argv()


def test_no_token_or_no_diarize_means_no_env_and_no_mask():
    assert TranscribeSpec("m.wav").child_env() == {}
    spec = TranscribeSpec("m.wav", hf_token=TOKEN, no_diarize=True)
    assert spec.child_env() == {}
    assert "--no-diarize" in spec.to_argv()
    assert ENV_HF_TOKEN not in spec.to_display()


def test_speaker_counts_and_language_reach_argv():
    argv = TranscribeSpec("m.wav", num_speakers=3, min_speakers=1,
                          language="fr").to_argv()
    assert argv[argv.index(CLI_FLAG_NUM_SPEAKERS) + 1] == "3"
    assert CLI_FLAG_MIN_SPEAKERS not in argv
    assert "fr" in argv


def test_output_stem_describes_the_run_without_diarization_when_no_token():
    import datetime
    stem = TranscribeSpec("/x/talk.wav").output_stem(
        datetime.datetime(2026, 1, 2, 3, 4, 5))
    assert stem.startswith("talk_")
    assert "backend-faster_whisper" in stem
    assert stem.endswith("no-diarization")
