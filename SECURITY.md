# Security policy

## Reporting a vulnerability

Do not open a public issue for a vulnerability. Use GitHub's private
vulnerability reporting: the "Report a vulnerability" button under this
repository's Security tab. Include reproduction steps and, where possible, a
minimal failing input. Use synthetic audio only, never a real recording of a
person.

## What the demo is, and what it is not

This repository is the demo build of a Streamlit app that transcribes
recordings on the machine it runs on.

- The demo meeting is fictional and its voices are synthetic.
- An upload stays in the session's temporary folder, which goes away when
  the container stops (in a host install, when the system clears `/tmp`).
  In demo mode every path field accepts only files in that folder.
- The demo has no LLM connection. The pages that would call one replay
  precomputed results.
- The app has no login. The run command in the README binds it to
  `127.0.0.1`; do not publish that port on a network without a reverse proxy
  that authenticates users.
- The README's run command starts the container with a read-only root
  filesystem and no capabilities (`--read-only --cap-drop=ALL`); the quadlet
  unit in `deploy/` is for a local install and sets neither. The image's build context excludes `live_sessions/`, `bench_out/` and the other
  folders in `.containerignore` and `.dockerignore`, so no recording or transcript from a local run
  enters the image.

Transcripts of real meetings are personal data. Keep them out of the demo
and out of any issue you open.

We aim to acknowledge reports within 72 hours. Only the latest version
receives security fixes.
