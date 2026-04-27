# cohere-cli

Transcribe **any audio/video file format** (via `ffmpeg`) using Cohere ASR from Transformers:

- `AutoProcessor.from_pretrained("CohereLabs/cohere-transcribe-03-2026")`
- `CohereAsrForConditionalGeneration.from_pretrained(..., device_map="auto")`

## Requirements

- Python 3.10+
- `ffmpeg` on your PATH (used to decode any media format into PCM audio)

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Optional (installs the `cohere-transcribe` command):

```bash
pip install -e .
```

## Usage

Transcribe a file and print to stdout:

```bash
cohere-transcribe path/to/media.mp4 --language en
```

Write outputs to disk:

```bash
cohere-transcribe input.mkv --text out/transcript.txt --json out/result.json
```

If you don’t install editable, you can run it as a module:

```bash
python -m cohere_cli.transcribe input.wav --language en
```

## Notes

- By default the CLI decodes media to **mono 16kHz** before sending to the model.
- Use `--device-map auto` (default) to let Transformers place weights on available devices.
