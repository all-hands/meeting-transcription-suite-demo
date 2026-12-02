# Precomputed results for the demo

`transcribe.json` holds page 3's transcription runs of the fictional
meeting's recording (`demo/sample/fictional_meeting.wav`): real runs of the
transcription CLI, one per backend and model, without and with diarization
(pyannote speaker-diarization-community-1), made on a GPU with the default
preprocessing by `scripts/make_demo_transcripts.py`. Each run keeps the
segments, the CLI's log and its time. The demo server runs no model, so
page 3 replays them, and page 1 cuts its rough transcript from the
faster-whisper `tiny` run.

Attribution for the stored output. These models made it under CC-BY-4.0:
NVIDIA's `nvidia/parakeet-tdt-0.6b-v3`, `nvidia/canary-1b-flash`,
`nvidia/canary-180m-flash` and `nvidia/canary-qwen-2.5b`
(https://huggingface.co/nvidia), and pyannote's
`pyannote/speaker-diarization-community-1` with its
`pyannote/wespeaker-voxceleb-resnet34-LM` embeddings
(https://huggingface.co/pyannote), licence CC-BY-4.0
(https://creativecommons.org/licenses/by/4.0/). The output is stored as the
models returned it, with the word timings removed. The others
are MIT (OpenAI Whisper, faster-whisper's conversions of it, Moonshine) or
Apache-2.0 (Granite Speech 4.1). No output of a non-commercial model is
stored; see THIRD_PARTY_LICENSES.md.

The LLM results below are different: they are invented.

Demo mode replays these on the three LLM pages (7 Polish, 8 Condense,
9 Transcript Summary) instead of calling an LLM: a demo server has no API
key and no outbound LLM access. They were made once from the
fictional meeting's diarized transcript (`demo/sample/fictional_meeting_diarized.json`).
They were written by hand, in the shape of the engine's output, and no model
was run to make them; they are as invented as the meeting. Each file's
`made_with` field says so. Each file names that transcript and its
SHA-256; a page replays a fixture only for that exact file.

- `polish.json`: the polished segments per level (`punct`, `punct+dedup`,
  `llm`) and the four-model comparison, in the transcript JSON format.
- `condense.json`: the text `condense_transcript` returns, per processing
  mode, aggressiveness and timestamp option (`mode|aggressiveness|ts`), and
  the four-model comparison.
- `summary.json`: the Markdown answer to each built-in analysis prompt
  (`config/analysis_prompts.json`), keyed by prompt id.
