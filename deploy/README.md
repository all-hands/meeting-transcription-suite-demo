# Container deployment (CPU-only)

`../Containerfile` (repo root) builds a CPU-only image of the suite, engine
included; `meeting-transcription.container` is a quadlet unit
(podman-systemd.unit(5)) that runs it as a systemd service.

## What you need

- podman; the unit is written for **rootless** podman with a systemd **user**
  session (for a system service, install the unit under
  `/etc/containers/systemd/` and change `WantedBy=` to `multi-user.target`).
- This repo. The engine ships inside it (`engine/`), so one clone is the
  whole build context.

## Build

From the repo root:

```bash
podman build -t localhost/meeting-transcription:latest .
```

`.containerignore` keeps this repo's `.venv`, `.git`, caches and any audio
or model weights out of the context. The image installs
`requirements.txt` under `constraints.txt`, the same tested set CI
installs. The first build downloads roughly 800 MB of
wheels (CPU torch plus the rest) and takes on the order of twenty minutes;
later builds are incremental thanks to the layer ordering.

## Run as a systemd user service

```bash
mkdir -p ~/.config/containers/systemd ~/meeting-recordings
cp deploy/meeting-transcription.container ~/.config/containers/systemd/
systemctl --user daemon-reload
systemctl --user start meeting-transcription.service
```

Then open <http://127.0.0.1:8501>. Put recordings in `~/meeting-recordings`
and type `/recordings/<file>` wherever a page asks for a path: the app
reads audio from typed paths and writes transcripts next to the input, and
that folder is the one host directory the container can see. The native
file-picker button and the Live Transcription microphone do not work in
the container (no desktop session and no sound device inside it); run the
app from a venv for those. The port is published on the host's
loopback only (`PublishPort=127.0.0.1:8501:8501`), matching the privacy
stance of `.streamlit/config.toml`; edit that line to `8501:8501` to serve
the LAN deliberately. Logs: `journalctl --user -u meeting-transcription.service -f`.

Start on boot without logging in:

```bash
loginctl enable-linger "$USER"
systemctl --user enable meeting-transcription.service
```

### Tokens and keys

Nothing is required to browse. The diarization pages need `HF_TOKEN` and the
pyannote model licences accepted on Hugging Face; the cloud LLM pages
need the provider keys. Pass them through a mode-600 env file:

```bash
install -m 600 /dev/null ~/.config/meeting-transcription.env
printf 'HF_TOKEN=hf_...\nANTHROPIC_API_KEY=...\n' >> ~/.config/meeting-transcription.env
```

Then add this line under `[Container]` in
`~/.config/containers/systemd/meeting-transcription.container`:

```ini
EnvironmentFile=%h/.config/meeting-transcription.env
```

and reload and restart:
`systemctl --user daemon-reload && systemctl --user restart meeting-transcription.service`.

### Volumes and user

The image runs as an unprivileged user (uid 1000). The unit's
`UserNS=keep-id:uid=1000,gid=1000` maps your host user onto it, so what the
app writes into `~/meeting-recordings` belongs to you.

- `~/meeting-recordings` → `/recordings` — your audio in, transcripts out.
  Change the host side of that `Volume=` line to use another folder.
- `meeting-transcription-hf` → `/data` — everything the app keeps: the
  Hugging Face cache (`/data/huggingface`; Whisper, pyannote and
  punctuation models download into it on first use), your custom summary
  prompts (`/data/config`) and the polish/condense result cache
  (`/data/cache`). All of it survives container recreation. Inspect:
  `podman volume inspect meeting-transcription-hf`; delete it to force a
  clean re-download (this also drops the custom prompts).
- `meeting-transcription-sessions` — optional mount for page 10's
  `live_sessions/` auto-saves, so they survive container recreation. To use
  it, add this line under `[Container]` in the unit, then reload and restart:

  ```ini
  Volume=meeting-transcription-sessions:/opt/meeting_transcription_suite/live_sessions:U
  ```

## GPU caveat

**This image is CPU-only.** torch 2.15.0 / torchaudio 2.11.1 come from the PyTorch CPU
wheel index exactly as the Containerfile does it
(`https://download.pytorch.org/whl/cpu`), so transcription and diarization
run on CPU — correct but slow: faster-whisper with `int8` is the usable
path, and pyannote diarization is the slowest step. For a GPU image,
install torch 2.15.0 / torchaudio 2.11.1 from PyPI (PyPI's default build of
these versions is CUDA 13.2, which pulls `cuda-toolkit==13.2.2`) plus
`nvidia-cublas-cu12` (faster-whisper needs `libcublas.so.12` on CUDA runs)
instead of the CPU index, tag it separately (e.g. `localhost/meeting-transcription:cuda`), and
give the container the GPU via CDI (`PodmanArgs=--device nvidia.com/gpu=all`
in the unit). Nothing else in the recipe changes.
Such an image contains NVIDIA's CUDA libraries, which are under NVIDIA's
licences, not the AGPL: read the notes in `THIRD_PARTY_LICENSES.md` before
you publish one.

## Removing

```bash
systemctl --user disable --now meeting-transcription.service
rm ~/.config/containers/systemd/meeting-transcription.container
systemctl --user daemon-reload
podman rmi localhost/meeting-transcription:latest
podman volume rm meeting-transcription-hf    # drops downloaded models
```
