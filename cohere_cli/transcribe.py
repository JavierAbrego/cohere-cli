from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from transformers import AutoProcessor, CohereAsrForConditionalGeneration


DEFAULT_MODEL = "CohereLabs/cohere-transcribe-03-2026"


@dataclass(frozen=True)
class AudioData:
    array: np.ndarray
    sampling_rate: int
    duration_s: float


def _run(cmd: list[str]) -> None:
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as e:
        raise RuntimeError(f"Required executable not found: {cmd[0]!r}") from e
    except subprocess.CalledProcessError as e:
        stderr = (e.stderr or b"").decode("utf-8", errors="replace")
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n\n{stderr}".rstrip()) from e


def _ensure_ffmpeg() -> None:
    _run(["ffmpeg", "-version"])


def _extract_audio_to_wav(
    media_path: Path,
    out_wav_path: Path,
    target_sr: int = 16_000,
    mono: bool = True,
) -> None:
    channels = "1" if mono else "2"
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(media_path),
            "-vn",
            "-ac",
            channels,
            "-ar",
            str(target_sr),
            "-f",
            "wav",
            str(out_wav_path),
        ]
    )


def _load_audio_any(media_path: Path, target_sr: int = 16_000) -> AudioData:
    _ensure_ffmpeg()
    if not media_path.exists():
        raise FileNotFoundError(str(media_path))

    with tempfile.TemporaryDirectory(prefix="cohere-transcribe-") as td:
        wav_path = Path(td) / "audio.wav"
        _extract_audio_to_wav(media_path, wav_path, target_sr=target_sr, mono=True)
        audio_array, sr = sf.read(wav_path, dtype="float32", always_2d=False)

    if audio_array.ndim == 2:
        audio_array = audio_array.mean(axis=1)
    if sr <= 0:
        raise RuntimeError(f"Invalid sampling rate: {sr}")

    duration_s = float(len(audio_array) / sr)
    return AudioData(array=np.asarray(audio_array, dtype=np.float32), sampling_rate=int(sr), duration_s=duration_s)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="cohere-transcribe",
        description="Transcribe any audio/video file using Cohere ASR (Transformers). Requires ffmpeg installed.",
    )
    p.add_argument("input", help="Path to an audio/video file (any format supported by ffmpeg).")
    p.add_argument("-m", "--model", default=DEFAULT_MODEL, help=f"Hugging Face model id (default: {DEFAULT_MODEL}).")
    p.add_argument("-l", "--language", default="en", help="Language code passed to the processor (default: en).")
    p.add_argument("--max-new-tokens", type=int, default=256, help="Max tokens to generate (default: 256).")
    p.add_argument("--device-map", default="auto", help="Transformers device_map for model loading (default: auto).")
    p.add_argument("--dtype", default=None, help="Optional dtype override (e.g. float16, bfloat16).")
    p.add_argument("--target-sr", type=int, default=16_000, help="Resample to this sampling rate (default: 16000).")
    p.add_argument("--json", dest="json_out", default=None, help="Write a JSON result to this path.")
    p.add_argument("--text", dest="text_out", default=None, help="Write transcript text to this path.")
    p.add_argument("--quiet", action="store_true", help="Only print the transcript (and file outputs).")
    return p.parse_args(argv)


def _maybe_torch_dtype(dtype_name: str | None):
    if dtype_name is None:
        return None
    import torch

    name = dtype_name.lower()
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unknown dtype: {dtype_name!r}. Use one of: {', '.join(sorted(mapping))}")
    return mapping[name]


def transcribe_file(
    media_path: Path,
    *,
    model_id: str = DEFAULT_MODEL,
    language: str = "en",
    max_new_tokens: int = 256,
    device_map: str = "auto",
    dtype: str | None = None,
    target_sr: int = 16_000,
) -> dict[str, Any]:
    audio = _load_audio_any(media_path, target_sr=target_sr)

    processor = AutoProcessor.from_pretrained(model_id)
    torch_dtype = _maybe_torch_dtype(dtype)
    model = CohereAsrForConditionalGeneration.from_pretrained(
        model_id,
        device_map=device_map,
        torch_dtype=torch_dtype,
    )

    inputs = processor(audio=audio.array, sampling_rate=audio.sampling_rate, return_tensors="pt", language=language)
    audio_chunk_index = inputs.get("audio_chunk_index")
    inputs.to(model.device, dtype=model.dtype)

    start = time.time()
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
    elapsed = time.time() - start

    text = processor.decode(
        outputs,
        skip_special_tokens=True,
        audio_chunk_index=audio_chunk_index,
        language=language,
    )[0]

    rtfx = (audio.duration_s / elapsed) if elapsed > 0 else None
    return {
        "input_path": str(media_path),
        "model": model_id,
        "language": language,
        "sampling_rate": audio.sampling_rate,
        "duration_s": audio.duration_s,
        "elapsed_s": elapsed,
        "rtfx": rtfx,
        "text": text,
        "words": len(text.split()),
    }


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    media_path = Path(args.input).expanduser()
    result = transcribe_file(
        media_path,
        model_id=args.model,
        language=args.language,
        max_new_tokens=args.max_new_tokens,
        device_map=args.device_map,
        dtype=args.dtype,
        target_sr=args.target_sr,
    )

    text = result["text"]
    if not args.quiet:
        print(f"Audio duration: {result['duration_s'] / 60:.1f} minutes")
        print(f"Transcribed in {result['elapsed_s']:.1f}s — RTFx: {result['rtfx']:.1f}" if result["rtfx"] else "Transcribed.")
        print(f"Transcription ({result['words']} words):")
    print(text)

    if args.text_out:
        out_path = Path(args.text_out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")

    if args.json_out:
        out_path = Path(args.json_out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
