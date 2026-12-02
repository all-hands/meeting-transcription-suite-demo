# Meeting Transcription Suite (demo)

A Streamlit app for preparing meeting recordings, transcribing them,
identifying speakers, and cleaning up transcripts. This repository is the
demo build: it starts in **demo mode** (the `DEMO_MODE` file at the root),
with a short fictional meeting preloaded so you can try every step without
uploading anything.

The meeting is the weekly sync of the *Lantern & Kettle Imaginary Bakery
Guild*. Every speaker, place and number in it is invented, and the voices
are synthetic (flite's built-in voices). `scripts/make_demo_meeting.py`
regenerates it byte for byte with the same flite build.

## Try it

```bash
podman build -t localhost/meeting-transcription-demo .
podman run --rm -p 127.0.0.1:8501:8501 --read-only --tmpfs /tmp \
    --cap-drop=ALL --memory=2g localhost/meeting-transcription-demo
```

Open <http://127.0.0.1:8501>. In demo mode the app runs no model, so the
container needs no network at run time and no writable root filesystem;
each browser session works in its own folder under `/tmp`.

Without a container: Python 3.11, PortAudio, libsndfile and FFmpeg, then
`pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt -c constraints.txt`
and `streamlit run app.py`. The extra index gives the CPU build of torch, as
in the image; without it pip pulls the CUDA build and its NVIDIA wheels.

## What the demo shows

1. **Sample Explorer**: the waveform of the fictional meeting; pick a window.
2. **Preprocessing Lab**: diagnose the audio and compare noise-reduction presets.
3. **Transcribe**: pick a backend and model (faster-whisper and Whisper in
   every size, Parakeet, Canary, Canary-Qwen, Granite 4.1, Moonshine), with
   or without speaker labels, and download the transcript. Voxtral and
   Granite 3.3 were not run for this release, so the demo does not offer
   them.
4. **Diarization Cleanup**: a fictional diarized transcript with typical
   faults (a split turn, a misassigned fragment, a hallucination) to fix.
5. **Consistency Check**: whether the preprocessing holds across the recording.
6. **Format Converter**: convert transcripts between TXT, SRT, VTT and JSON.
7. **Polish**, 8. **Condense** and 9. **Transcript Summary**: these send the
   transcript to an LLM. The demo server has no LLM, so their run buttons
   replay results precomputed for the fictional meeting's diarized
   transcript (`demo/precomputed/`), shown through the pages' usual result
   panels.
10. **Live Transcription**: off in the demo (see below).
11. **Review Transcript**: hear each segment of the fictional meeting,
   correct its words or speaker, and watch the transcript's word error
   rate against your corrections. Your decisions stay in your session's
   temporary folder.

**What runs and what is replayed.** In demo mode the app runs no model,
so a hosted demo costs its server almost nothing. Page 3's runs are real
runs of each model on the fictional meeting, made once on a GPU and stored
in `demo/precomputed/transcribe.json`: the demo replays the chosen run's
log and transcript, and page 1 cuts its rough transcript from the stored
`tiny` run. The LLM results of pages 7 to 9 are not computed either: they
are invented results replayed for the fictional meeting, and their timings
are illustrative. Your own recording is not transcribed in demo mode.

**Run everything yourself.** Start the app with demo mode off and every
page runs for real on your machine: `MEETING_SUITE_DEMO=0 streamlit run app.py`
(or `-e MEETING_SUITE_DEMO=0` with the container, which has the CPU backends
only and needs a writable `/data` volume, so leave out `--read-only` or
mount one, to download other models). The GPU backends need a
CUDA install of torch and the packages in `requirements-optional.txt`;
diarization needs a Hugging Face token with the pyannote model licences
accepted; the LLM pages need a local Ollama or a provider key.

Page 10 (Live Transcription from a microphone) shows a notice in the
demo: a demo server has no microphone. The live LLM calls and the
microphone work in a local install with demo mode off
(`MEETING_SUITE_DEMO=0`).

The page-by-page guide is in [USER_GUIDE.md](USER_GUIDE.md).

You may upload your own recording (up to 10 MB) in the sidebar; it stays
in your session's temporary folder, which goes away when the container
stops (in a host install, when the system clears `/tmp`).

## GPU backends in a local install

With demo mode off, page 3 and the CLI offer the GPU backends. Every model
the demo replays was run through the CLI on a 16 GB GPU for this release,
the canary backend's default `nvidia/canary-1b-flash` included. Voxtral and
Granite 3.3 were not run for this release.

## Run the tests

From the repository root, with the requirements and pytest installed
(`pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt -c constraints.txt pytest`):
`python -m pytest -q`.
Tests that need an optional package skip with a reason.

## Contributing

This repository is a one-way export of the project's development repository, made
from its committed code without the history. Changes are made there and exported again,
so pull requests are not merged here. Issues are welcome.

## License

GNU AGPL v3.0 or later, see [LICENSE](LICENSE).
Third-party packages and the model weights the app downloads have their own
licences, listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Some
optional models are for non-commercial use only (for example
`nvidia/canary-1b`, which the canary backend offers beside its CC-BY-4.0
default `nvidia/canary-1b-flash`), and a GPU install pulls NVIDIA's CUDA
libraries under NVIDIA's licence.
