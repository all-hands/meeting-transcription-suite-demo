FROM python:3.11-slim

LABEL org.opencontainers.image.title="Meeting Transcription Suite (CPU)" \
      org.opencontainers.image.description="Streamlit meeting-transcription suite with its engine; CPU-only (torch from the PyTorch CPU wheel index)" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later"

RUN apt-get update \
    && apt-get install -y --no-install-recommends libportaudio2 libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/meeting_transcription_suite
COPY requirements.txt constraints.txt ./
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir \
       --extra-index-url https://download.pytorch.org/whl/cpu \
       -c constraints.txt torch torchaudio

RUN python -m pip install --no-cache-dir \
       --extra-index-url https://download.pytorch.org/whl/cpu \
       -r requirements.txt -c constraints.txt

COPY . /opt/meeting_transcription_suite/

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data/huggingface /data/config /data/cache \
       /opt/meeting_transcription_suite/live_sessions \
    && chown -R app:app /data /opt/meeting_transcription_suite/live_sessions
USER app
ENV HF_HOME=/data/huggingface \
    XDG_CONFIG_HOME=/data/config \
    XDG_CACHE_HOME=/data/cache \
    PYTHONUNBUFFERED=1

EXPOSE 8501

# SECURITY: .streamlit/config.toml binds the server to 127.0.0.1 on purpose
# (loopback only, no LAN exposure). The flags below bind 0.0.0.0 inside the
# container so the published port can reach it; the host side stays on
# loopback (PublishPort in deploy/meeting-transcription.container). The file is
# left untouched.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
