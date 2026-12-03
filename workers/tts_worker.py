"""Text-to-speech worker: speak a list of lines in a cloned voice with SILMA TTS.

Run it in the TTS environment, as its own process:

    envs\\tts\\Scripts\\python.exe workers\\tts_worker.py --job tts_job.json

tts_job.json:
{
  "ref_audio": "ref.wav",          # clean speech, <= 8 s, mono
  "ref_text": "exact words spoken in ref.wav",
  "out_dir": "clips/",
  "items": [{"id": 0, "text": "...", "duration": 2.8}, ...]   # duration optional (seconds)
}
Writes out_dir/<id>.wav (24 kHz mono) and out_dir/manifest.json.

How duration works: SILMA (F5-TTS) is told how many audio frames to produce.
With "duration" set, each line is generated to that exact length, which is how
the dub stays in sync with the video. Without it, SILMA estimates a natural
length from the reference voice's speaking rate, capped at MAX_CHARS_PER_SEC:
a fast reference makes the estimate too short, and SILMA then swallows words
(usually the first one). An item's "pace" (default 1.0) slows it further.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pronounce  # noqa: E402
from common import (  # noqa: E402
    MODELS_DIR,
    PROJECT_ROOT,
    enable_system_certs,
    is_cuda_oom,
    log_vram,
    setup_logging,
    write_json,
)

log = setup_logging("tts")

SILMA_DIR = MODELS_DIR / "silma-tts"
HF_CACHE = MODELS_DIR / "hf"
LEXICON_AR = PROJECT_ROOT / "pronunciation" / "ar.txt"
MAX_REF_SECONDS = 8.0     # SILMA cuts longer refs and then re-transcribes them with a 2nd Whisper
MAX_CHUNK_CHARS = 110      # SILMA splits text above 120 chars; we split first to control timing
# Fastest allowed speech, in letters per second without tashkeel. Tested 2026-12-03:
# Arabic at ~13.6 dropped words in almost every line, at 11-12 it was mostly clean.
MAX_CHARS_PER_SEC = {"ar": 11.5, "en": 15.0}
ARABIC = re.compile(r"[؀-ۿ]")
TASHKEEL = re.compile(r"[ً-ْٰ]")


def stub_nemo() -> None:
    """SILMA imports nemo_text_processing (needs pynini: no Windows build) at import
    time, but only uses it for number normalization, which we do ourselves."""
    names = ["nemo_text_processing", "nemo_text_processing.text_normalization",
             "nemo_text_processing.text_normalization.normalize"]
    for n in names:
        sys.modules.setdefault(n, types.ModuleType(n))

    class Normalizer:  # never called: we pass enable/normalize flags off
        def __init__(self, *a, **k):
            raise RuntimeError("nemo text normalization is not available on this setup")

    sys.modules[names[-1]].Normalizer = Normalizer


def normalize_numbers(text: str) -> str:
    """Spell out digits (SILMA reads words more reliably than digits)."""
    from num2words import num2words

    lang = "ar" if ARABIC.search(text) else "en"

    def repl(m: re.Match) -> str:
        s = m.group(0).replace(",", "")
        try:
            return num2words(float(s) if "." in s else int(s), lang=lang)
        except Exception:
            return m.group(0)

    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return re.sub(r"\d+(?:[.,]\d+)*", repl, text)


def split_text(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split at punctuation (then at spaces) so every piece is <= limit chars."""
    if len(text) <= limit:
        return [text]
    units: list[str] = []
    for clause in re.split(r"(?<=[.!?؟،,;؛:])\s+", text):
        if len(clause) <= limit:
            units.append(clause)
            continue
        cur = ""
        for w in clause.split():
            if cur and len(cur) + 1 + len(w) > limit:
                units.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        if cur:
            units.append(cur)
    out: list[str] = []
    cur = ""
    for u in units:
        if cur and len(cur) + 1 + len(u) > limit:
            out.append(cur)
            cur = u
        else:
            cur = f"{cur} {u}".strip()
    if cur:
        out.append(cur)
    return out


class Silma:
    def __init__(self, device: str, nfe_step: int):
        stub_nemo()
        import torch  # noqa: F401
        from importlib.resources import files
        from hydra.utils import get_class
        from omegaconf import OmegaConf
        from silma_tts.infer import utils_infer as U

        self.U = U
        self.device = device
        self.nfe_step = nfe_step
        cfg = OmegaConf.load(str(files("silma_tts").joinpath("config.yaml")))
        model_cls = get_class(f"silma_tts.model.{cfg.model.backbone}")
        self.sr = cfg.model.mel_spec.target_sample_rate
        t0 = time.perf_counter()
        self.vocoder = U.load_vocoder(cfg.model.mel_spec.mel_spec_type, False, None, device, str(HF_CACHE))
        self.model = U.load_model(model_cls, cfg.model.arch, str(SILMA_DIR / "model.pt"),
                                  cfg.model.mel_spec.mel_spec_type, str(SILMA_DIR / "vocab.txt"),
                                  "euler", False, device)
        U.load_tashkeel_model()
        log.info("SILMA loaded on %s in %.1fs", device, time.perf_counter() - t0)

    def prepare_ref(self, ref_audio: Path, ref_text: str) -> tuple[str, str, float]:
        import soundfile as sf

        ref_file, ref_text = self.U.preprocess_ref_audio_text(str(ref_audio), ref_text, show_info=log.debug)
        info = sf.info(ref_file)
        return ref_file, ref_text, info.frames / info.samplerate

    def diacritize(self, text: str, lexicon: pronounce.Lexicon | None = None) -> str:
        """Add Arabic tashkeel (CATT) up front, the same way SILMA would, then
        fix known CATT mistakes with the pronunciation lexicon.

        Done here, before splitting, because tashkeel nearly doubles the
        character count: if SILMA added it later, its own 120-char chunking
        would split our piece again and give each half the full duration.
        SILMA skips its own tashkeel when the text already has some, so the
        lexicon fixes reach the voice unchanged.
        """
        U = self.U
        if not ARABIC.search(text):
            return text
        # Partial marks (e.g. a glossary term like "المُرسِل") would make SILMA
        # think the whole line is already diacritized and skip the rest, so
        # remove them and diacritize the full line consistently. The glossary
        # marks come back through the lexicon.
        text = TASHKEEL.sub("", text)
        text = re.sub(U.arabic_sentence_with_punct,
                      lambda m: U.tashkeel_model.do_tashkeel(m.group(0)), text)
        if lexicon:
            text, changes = lexicon.apply(text)
            if changes:
                log.info("Pronunciation fixes: %s", ", ".join(f"{a} -> {b}" for a, b in changes))
        return text

    def diacritize_item(self, item: dict, lexicon: pronounce.Lexicon | None = None) -> str:
        """Text to speak. A piece of a longer line ("line", "first_word") gets its tashkeel
        from the whole line: case endings depend on the words before the piece."""
        text = item["text"].strip()
        line = item.get("line")
        if line and line != text:
            words = self.diacritize(normalize_numbers(line), lexicon).split()
            if len(words) == len(line.split()):
                first, count = item["first_word"], len(text.split())
                piece = " ".join(words[first:first + count])
                return piece + (text[-1] if text[-1] in "،," and piece[-1] not in "،," else "")
        return self.diacritize(normalize_numbers(text), lexicon)

    @staticmethod
    def safe_speed(ref_text: str, ref_seconds: float, text: str, pace: float) -> float:
        """SILMA speed factor (<= 1) that keeps the line under MAX_CHARS_PER_SEC."""
        # The length SILMA would pick on its own (same formula as silma_tts utils_infer).
        marks = len(TASHKEEL.findall(text))
        factor = 1.3 if marks / len(text) > 0.2 else 1.0
        if len(text) < 25:
            factor /= 1.3
        estimate = ref_seconds / len(ref_text) * len(text) / factor
        limit = MAX_CHARS_PER_SEC["ar" if ARABIC.search(text) else "en"]
        return min(1.0, estimate * limit / (len(text) - marks)) * pace

    def speak(self, ref_file: str, ref_text: str, ref_seconds: float, text: str,
              seconds: float | None, pace: float = 1.0):
        """Generate one piece (<= MAX_CHUNK_CHARS). Returns a float32 numpy array."""
        fix = (ref_seconds + seconds) if seconds else None
        wav, _, _ = self.U.infer_process(
            ref_file, ref_text, text, self.model, self.vocoder,
            show_info=log.debug, progress=None, nfe_step=self.nfe_step,
            speed=self.safe_speed(ref_text, ref_seconds, text, pace),
            fix_duration=fix, device=self.device, force_tashkeel=True,
        )
        return wav


def trim_silence(wav, sr: int, top_db: float = 40.0, pad: float = 0.05):
    """Cut leading/trailing near-silence so the clip length is the speech length."""
    import numpy as np

    if wav.size == 0:
        return wav
    thr = float(np.max(np.abs(wav))) * (10 ** (-top_db / 20))
    idx = np.nonzero(np.abs(wav) > thr)[0]
    if idx.size == 0:
        return wav[:0]
    p = int(pad * sr)
    return wav[max(0, idx[0] - p): min(len(wav), idx[-1] + p)]


def run(job: dict, device: str, nfe_step: int, seed: int) -> dict:
    import numpy as np
    import soundfile as sf
    import torch

    torch.manual_seed(seed)
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    glossary = Path(job["glossary"]) if job.get("glossary") else None
    # "pronunciation": false turns the fixes off (for A/B listening tests).
    lexicon = pronounce.load(LEXICON_AR if job.get("pronunciation", True) else None,
                             glossary if job.get("pronunciation", True) else None)
    log.info("Pronunciation lexicon: %d always, %d command entries",
             len(lexicon.always), len(lexicon.command))
    tts = Silma(device, nfe_step)
    log_vram(log, "after load")
    try:
        ref_file, ref_text, ref_seconds = tts.prepare_ref(Path(job["ref_audio"]), job["ref_text"])
        log.info("Reference: %.2fs (incl. padding) | %s", ref_seconds, ref_text)
        results = []
        for item in job["items"]:
            t0 = time.perf_counter()
            item_seed = item.get("seed", seed)
            torch.manual_seed(item_seed)
            text = tts.diacritize_item(item, lexicon)
            pieces = split_text(text)
            total = item.get("duration")
            gap = 0.15
            waves = []
            for p in pieces:
                share = None
                if total:
                    speak_time = max(total - gap * (len(pieces) - 1), 0.5)
                    share = max(speak_time * len(p) / sum(len(x) for x in pieces), 0.4)
                waves.append(tts.speak(ref_file, ref_text, ref_seconds, p, share,
                                       item.get("pace", 1.0)))
                if len(waves) < len(pieces):
                    waves.append(np.zeros(int(gap * tts.sr), dtype=np.float32))
            wav = trim_silence(np.concatenate(waves).astype(np.float32), tts.sr)
            path = out_dir / f"{item.get('out_name', item['id'])}.wav"
            sf.write(path, wav, tts.sr)
            got = len(wav) / tts.sr
            results.append({"id": item["id"], "text": item["text"], "spoken_text": text,
                            "seed": item_seed, "pace": item.get("pace", 1.0),
                            "pieces": len(pieces), "requested_duration": total,
                            "duration": round(got, 3), "file": str(path),
                            "gen_seconds": round(time.perf_counter() - t0, 2)})
            log.info("[%s] %.2fs audio (asked %s) in %.1fs: %s", item["id"], got,
                     f"{total:.2f}s" if total else "auto", time.perf_counter() - t0, text)
        log_vram(log, "after generation")
        return {"device": device, "nfe_step": nfe_step, "seed": seed, "sample_rate": tts.sr,
                "ref_text": ref_text, "items": results}
    finally:
        del tts
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, type=Path)
    ap.add_argument("--nfe-step", type=int, default=32, help="16 = faster, 32 = better quality")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--cpu-only", action="store_true")
    args = ap.parse_args()

    enable_system_certs()
    import os
    os.environ.setdefault("HF_HOME", str(HF_CACHE))
    job = json.loads(args.job.read_text(encoding="utf-8"))

    import soundfile as sf
    ref = sf.info(job["ref_audio"])
    if ref.frames / ref.samplerate > MAX_REF_SECONDS:
        log.error("Reference audio is %.1fs; keep it <= %.0fs", ref.frames / ref.samplerate, MAX_REF_SECONDS)
        return 2

    import torch
    devices = ["cpu"] if args.cpu_only or not torch.cuda.is_available() else ["cuda", "cpu"]
    log_vram(log, "at start")
    for device in devices:
        try:
            result = run(job, device, args.nfe_step, args.seed)
            write_json(Path(job.get("manifest") or Path(job["out_dir"]) / "manifest.json"), result)
            log.info("Done: %d clips -> %s", len(result["items"]), job["out_dir"])
            return 0
        except Exception as exc:
            kind = "CUDA out of memory" if is_cuda_oom(exc) else type(exc).__name__
            log.warning("TTS on %s failed (%s): %s", device, kind, exc)
            gc.collect()
            if device == devices[-1]:
                raise
    return 1


if __name__ == "__main__":
    sys.exit(main())
