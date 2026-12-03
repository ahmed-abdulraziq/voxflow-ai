"""Speech-to-text worker: transcribe one audio file with faster-whisper.

Run it in the STT environment, as its own process:

    envs\\stt\\Scripts\\python.exe workers\\stt_worker.py --input in.wav --output transcript.json

It tries the GPU first and falls back step by step:
    cuda/int8_float16 -> cuda/int8 -> cpu/int8
An out-of-memory or CUDA error on one step moves on to the next.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    MODELS_DIR,
    add_nvidia_dll_dirs,
    enable_system_certs,
    is_cuda_oom,
    log_vram,
    setup_logging,
    write_json,
)

log = setup_logging("stt")

DEFAULT_MODEL_DIR = MODELS_DIR / "whisper-large-v3-turbo"
HF_REPO = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
ALLOWED_LANGS = ("ar", "en")
ATTEMPTS = [("cuda", "int8_float16"), ("cuda", "int8"), ("cpu", "int8")]


def ensure_model(model_dir: Path) -> Path:
    if (model_dir / "model.bin").exists():
        return model_dir
    log.info("Model not found locally, downloading %s -> %s", HF_REPO, model_dir)
    from huggingface_hub import snapshot_download

    snapshot_download(HF_REPO, local_dir=str(model_dir))
    return model_dir


def pick_language(model, audio, forced: str | None) -> tuple[str, float]:
    """Detect the language, limited to Arabic and English."""
    if forced:
        return forced, 1.0
    _, _, all_probs = model.detect_language(audio)
    probs = {lang: p for lang, p in all_probs}
    best = max(ALLOWED_LANGS, key=lambda l: probs.get(l, 0.0))
    log.info(
        "Language probabilities: ar=%.3f en=%.3f (top overall: %s)",
        probs.get("ar", 0.0), probs.get("en", 0.0), all_probs[0][0],
    )
    return best, probs.get(best, 0.0)


def run(audio_path: Path, model_dir: Path, device: str, compute_type: str,
        language: str | None, beam_size: int, threads: int) -> dict:
    from faster_whisper import WhisperModel, decode_audio

    t0 = time.perf_counter()
    model = WhisperModel(
        str(model_dir), device=device, compute_type=compute_type,
        cpu_threads=threads, num_workers=1,
    )
    log.info("Loaded model on %s/%s in %.1fs", device, compute_type, time.perf_counter() - t0)
    log_vram(log, "after load")
    try:
        audio = decode_audio(str(audio_path), sampling_rate=16000)
        lang, lang_prob = pick_language(model, audio, language)

        t1 = time.perf_counter()
        segments_iter, info = model.transcribe(
            audio,
            language=lang,
            task="transcribe",
            beam_size=beam_size,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            word_timestamps=True,
            # Lectures are long monologues; conditioning on previous text makes
            # Whisper prone to repetition loops, so keep segments independent.
            condition_on_previous_text=False,
        )
        segments = []
        for s in segments_iter:  # the generator does the actual decoding
            segments.append({
                "id": len(segments),
                "start": round(s.start, 3),
                "end": round(s.end, 3),
                "text": s.text.strip(),
                "avg_logprob": round(s.avg_logprob, 4),
                "no_speech_prob": round(s.no_speech_prob, 4),
                "words": [
                    {"start": round(w.start, 3), "end": round(w.end, 3),
                     "word": w.word, "prob": round(w.probability, 4)}
                    for w in (s.words or [])
                ],
            })
        elapsed = time.perf_counter() - t1
        log_vram(log, "after transcribe")
        return {
            "language": lang,
            "language_probability": round(lang_prob, 4),
            "duration": round(info.duration, 3),
            "device": device,
            "compute_type": compute_type,
            "transcribe_seconds": round(elapsed, 2),
            "segments": segments,
        }
    finally:
        del model
        gc.collect()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--language", choices=ALLOWED_LANGS, default=None,
                    help="Skip detection and force this language")
    ap.add_argument("--beam-size", type=int, default=3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--download-only", action="store_true")
    args = ap.parse_args()

    enable_system_certs()
    model_dir = ensure_model(args.model_dir)
    if args.download_only:
        return 0
    if not args.input.exists():
        log.error("Input file not found: %s", args.input)
        return 2

    dlls = add_nvidia_dll_dirs()
    log.debug("NVIDIA DLL dirs: %s", dlls)
    log_vram(log, "at start")

    attempts = [a for a in ATTEMPTS if not (args.cpu_only and a[0] == "cuda")]
    errors = []
    for device, compute_type in attempts:
        try:
            result = run(args.input, model_dir, device, compute_type,
                         args.language, args.beam_size, args.threads)
            result["fallback_errors"] = errors
            write_json(args.output, result)
            log.info("Wrote %d segments (%s) to %s",
                     len(result["segments"]), result["language"], args.output)
            return 0
        except Exception as exc:  # CUDA init failure, OOM, missing DLL...
            kind = "CUDA out of memory" if is_cuda_oom(exc) else type(exc).__name__
            log.warning("%s/%s failed (%s): %s", device, compute_type, kind, exc)
            errors.append({"device": device, "compute_type": compute_type, "error": str(exc)})
            gc.collect()
    log.error("All attempts failed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
