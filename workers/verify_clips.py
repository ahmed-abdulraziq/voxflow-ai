"""Check generated speech: transcribe each clip with Whisper and compare it with
the text it was supposed to say. Catches skipped/extra/garbled words.

Run in the STT environment:
    envs\\stt\\Scripts\\python.exe workers\\verify_clips.py --manifest clips\\manifest.json
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import add_nvidia_dll_dirs, setup_logging, write_json  # noqa: E402
from stt_worker import ATTEMPTS, DEFAULT_MODEL_DIR  # noqa: E402

log = setup_logging("verify")
TASHKEEL = re.compile(r"[ً-ْٰـ]")


def norm(text: str) -> list[str]:
    """Compare words, ignoring diacritics, punctuation, case and common Arabic letter variants."""
    t = TASHKEEL.sub("", text.lower())
    t = re.sub(r"[إأآا]", "ا", t).replace("ى", "ي").replace("ة", "ه")
    # Whisper spells the hamza differently from the text (المسؤولية / المسئولية): not a speech error.
    t = re.sub(r"[ؤئء]", "", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return t.split()


def similarity(expected: str, heard: str) -> float:
    return difflib.SequenceMatcher(None, norm(expected), norm(heard)).ratio()


def word_mismatches(expected: str, heard: str) -> list[dict]:
    """Every word that was dropped, added or said differently.

    Strict on purpose: in tests every mismatch on this setup was a real
    pronunciation error (e.g. "الفعّال" heard as "الفعوال"), not ASR noise."""
    a, b = norm(expected), norm(heard)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            out.append({"op": op, "expected": " ".join(a[i1:i2]), "heard": " ".join(b[j1:j2])})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--threshold", type=float, default=0.8, help="min word similarity to pass")
    ap.add_argument("--out", type=Path, help="result JSON (default: verify.json next to the manifest)")
    ap.add_argument("--loose", action="store_true", help="pass on similarity alone (ignore single-word errors)")
    args = ap.parse_args()

    add_nvidia_dll_dirs()
    from faster_whisper import WhisperModel

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    model = None
    for device, ct in ATTEMPTS:
        try:
            model = WhisperModel(str(DEFAULT_MODEL_DIR), device=device, compute_type=ct)
            break
        except Exception as e:
            log.warning("%s/%s failed: %s", device, ct, e)
    results = []
    for item in manifest["items"]:
        lang = "ar" if re.search(r"[؀-ۿ]", item["text"]) else "en"
        segs, _ = model.transcribe(item["file"], language=lang, beam_size=3, vad_filter=False)
        heard = " ".join(s.text.strip() for s in segs)
        score = similarity(item["spoken_text"], heard)
        mism = word_mismatches(item["spoken_text"], heard)
        ok = score >= args.threshold and (args.loose or not mism)
        results.append({"id": item["id"], "file": item["file"], "expected": item["text"], "heard": heard,
                        "similarity": round(score, 3), "word_errors": len(mism),
                        "mismatches": mism, "pass": ok})
        log.info("[%s] %s %.2f, %d word error(s) | heard: %s%s", item["id"], "PASS" if ok else "FAIL",
                 score, len(mism), heard,
                 "".join(f" | '{m['expected']}' -> '{m['heard']}'" for m in mism))
    write_json(args.out or args.manifest.with_name("verify.json"),
               {"threshold": args.threshold, "items": results})
    return 0 if all(r["pass"] for r in results) else 3


if __name__ == "__main__":
    sys.exit(main())
