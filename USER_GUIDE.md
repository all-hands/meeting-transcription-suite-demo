# User guide: the demo

This guide follows the demo in the order most visitors use it. Every name,
speaker and number in the meeting is invented; see the [README](README.md)
for how to run the app. The app starts in demo mode, with the fictional
meeting already loaded on every page.

## Before you start

- The meeting is about a minute of synthetic speech from the fictional
  *Lantern & Kettle Imaginary Bakery Guild*. Its transcript is in the app
  already; you do not need to upload anything.
- You may upload your own recording in the sidebar (up to 10 MB). It stays
  in your session's temporary folder, which goes away when the container
  stops (in a host install, when the system clears `/tmp`).
- Outside the demo, the same pages need more: diarization needs a Hugging
  Face token, the LLM pages need a provider key or a local Ollama server,
  and page 10 needs a microphone. The demo has none of these, so each page
  below says what it does here instead.

## 1. Sample Explorer

- Drag the sliders to choose a window of the recording, then press
  **Preview original sample** to hear it.
- **Rough transcript of this sample** shows the window's text from a stored
  run of the small Whisper `tiny` model. Expect a rough text, not a finished
  transcript.

## 2. Preprocessing Lab

- **Auto-analyze sample** goes through the steps its caption lists:
  calibrate, compare all presets, and pick the best.
- **Auto-optimize** runs every preset on the sample and ranks them.
- The noise-reduction, filter, normalisation, compression and gate settings
  sit in expanders. Change one and run the sample again to hear the effect.
- **Load all players** puts every preset side by side. **Process chosen
  preset for download** renders the file you can download.

## 3. Transcribe

- The backends and models that ran on the GPU used for the stored runs are
  offered: faster-whisper and Whisper in all their sizes, Parakeet, Canary,
  Canary-Qwen, Granite 4.1 and Moonshine. Untick **Skip diarization** to get
  speaker labels.
- The demo server runs no model. **Run full transcription** replays a real
  run of the chosen model on the fictional meeting, made once on a GPU: you
  see its log and get its transcript in the formats you pick. **Estimate
  Wait Time** says how long that run took.
- Language, speaker count, preprocessing and duration settings are not
  replayed; the stored runs used the defaults.
- Your own recording and the **Batch** tab are transcribed in a local
  install (see the README).

## 4. Diarization Cleanup

- The page opens on a fictional diarized transcript with typical faults: a
  split turn, a fragment given to the wrong speaker, and a hallucinated line.
- **Quality Diagnostics** shows measures of the transcript's quality.
  **Run Automatic Cleanup** applies the automatic fixes.
- By hand: rename or merge speakers, delete a segment with its trash button,
  and step back with **Undo** or **Reset to original**.

## 5. Consistency Check

- The demo tests four consecutive clips of ten seconds each, from a chosen
  start. The clip duration and number of clips are sliders in the sidebar.
- **Process clips** measures each clip with the settings from pages 2 and 3.
  The option to transcribe each clip with Whisper works in a local install;
  the demo server runs no model.
- The metrics table is in an expander; the slider previews one clip at a time.

## 6. Format Converter

- The **Format Gallery** expander shows a sample of each of the 24 output
  formats.
- Choose the input method (paste text, upload a file or select a file) and
  its format: TXT, JSON, SRT, WebVTT or Dialogue.
- Then pick one or more output formats, each with its own download button:
  - Base: TXT (Timestamped), JSON, SRT (Subtitles), WebVTT (Subtitles),
    Dialogue.
  - TXT variants: Dialogue (Clean), Interview, Screenplay, Chat, Paragraphs
    (Timestamped), Meeting Minutes, Narrative, Script (Simple), Dialogue
    (Timestamped).
  - Markdown: Simple, Headers, Blockquotes, Table, Collapsed, Timeline,
    Interview, Dialogue Timestamped, Paragraphs Timestamped.
  - LaTeX: Paragraphs Timestamped.
- **Preview Sample** shows what the chosen format looks like before you
  convert. **Convert** shows the result with a download button for each
  format.
- **Convert All Files** converts every transcript in a folder; it works in
  a local install, not in the demo.

## 7. Polish, 8. Condense and 9. Transcript Summary

These three pages send the transcript to an LLM outside the demo. In the
demo they replay results stored for the fictional meeting, through the same
result panels, and make no network call.

- **Polish** (page 7): pick a level and press **Run polish** to see the
  before and after and the character diff. The N-way comparison button
  replays the stored comparison.
- **Condense** (page 8): pick a processing mode, an aggressiveness level and
  whether to keep timestamps, then press **Run Condensation**. Each
  combination of options has its own stored result. **Run Comparison**
  replays the stored comparison.
- **Transcript Summary** (page 9): choose prompts from the list and press
  **Generate Analysis**. The results stream in as they would from a model.
  Creating, editing or deleting prompts is turned off in the demo.

Any transcript other than the fictional meeting has no stored result, so the
run buttons on these pages are disabled for it.

## 10. Live Transcription

The demo server has no microphone, so this page shows a notice instead of
the recorder. The live recorder runs in a local install with demo mode off.

## 11. Review Transcript

- The fictional meeting's diarized transcript and its recording are loaded.
  Each segment plays on its own; press **🎲 Random** for a fair sample.
- Fix the text or pick another speaker, then press **✅ Save and next**.
  The **Word error rate** at the top compares the machine text with your
  corrections and appears after the first save.
- To score other transcripts of the same meeting (for example one you made
  on page 3), list their paths in the sidebar, one per line.
- **Write** saves the corrected transcript and a paragraph version beside
  the original, in your session's temporary folder.
