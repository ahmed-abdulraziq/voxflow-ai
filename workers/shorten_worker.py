"""Rephrase translated lines that are too long to fit their time slot.

    python workers\\shorten_worker.py --translation translation_ar.json --requests shorten.json

shorten.json: [{"id": 3, "ratio": 0.8}, ...]  -> rewrite line 3 to about 80% of its length.
The translation file is updated in place; the previous wording is kept in
"long_translation". Lines that cannot be shortened safely are left unchanged.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import setup_logging, write_json  # noqa: E402
from translate_worker import (  # noqa: E402
    DEFAULT_MODEL, LANG_NAMES, Ollama, OllamaError, script_ok,
)
from check_translation import check_line  # noqa: E402

log = setup_logging("shorten")

SYSTEM = """You edit {target_name} voice-over lines for a dubbed course video.
The line below takes too long to say in its time slot. Rewrite it so it is about {pct}% as long, keeping the COMPLETE meaning of the {source_name} original: drop only filler and redundant words, prefer shorter synonyms and simpler structure. Never remove information, names, numbers or technical terms.
Keep these terms exactly: {glossary}
Write numbers as words. Output only the rewritten {target_name} line."""


def plain(text: str) -> str:
    """Compare Arabic without diacritics/tatweel and with unified letter variants."""
    t = re.sub(r"[ً-ْٰـ]", "", text)
    return re.sub(r"[إأآ]", "ا", t).replace("ى", "ي").lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--translation", required=True, type=Path)
    ap.add_argument("--requests", required=True, type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--think", choices=["true", "false"], default=None)
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()

    data = json.loads(args.translation.read_text(encoding="utf-8"))
    reqs = {r["id"]: r["ratio"] for r in json.loads(args.requests.read_text(encoding="utf-8"))}
    target = data["target_language"]
    names = {"source_name": LANG_NAMES[data["source_language"]], "target_name": LANG_NAMES[target]}
    # Only the course glossary (written by a person) is locked. The model's own
    # terms may be reworded shorter (e.g. "اللوحة الجانبية اليسرى" -> "اللوحة اليسرى");
    # the meaning check below still rejects a rewording that loses information.
    # Older translation files have no "user_glossary": lock nothing extra there.
    locked = data.get("user_glossary", "")
    glossary = "; ".join(locked.splitlines()) or "(none)"
    llm = Ollama(args.model, 4096, 300, None if args.think is None else args.think == "true")
    terms = [(src.strip().lower(), dst.strip()) for src, dst in
             (l.split("=", 1) for l in locked.splitlines() if "=" in l)
             if src.strip() and dst.strip()]
    try:
        segs = data["segments"]
        for idx, seg in enumerate(segs):
            if seg["id"] not in reqs:
                continue
            ratio = max(0.6, min(0.95, reqs[seg["id"]]))
            current = seg["translation"]
            system = SYSTEM.format(**names, pct=round(ratio * 100), glossary=glossary)
            max_words = max(3, int(len(current.split()) * ratio))
            user = (f"{names['source_name']} original: {seg['text']}\n{names['target_name']} line: {current}\n"
                    f"Use at most {max_words} words.")
            best = None
            for attempt in range(1, args.retries + 1):
                try:
                    reply = llm.chat(system, user, temperature=0.3 * attempt).strip().strip('"').splitlines()[0].strip()
                except (OllamaError, IndexError) as e:
                    log.warning("[%s] attempt %d failed: %s", seg["id"], attempt, e)
                    continue
                if not script_ok(reply, target) or len(reply) >= len(current) or len(reply) < 0.5 * len(current):
                    log.info("[%s] rejected (len %d vs %d): %s", seg["id"], len(reply), len(current), reply)
                    if len(reply) >= len(current):
                        user += (f"\nThis answer was not shorter, so it is useless: {reply}\n"
                                 f"Restructure the sentence. At most {max_words} words.")
                    continue
                # Hard guard (no model involved): glossary terms that the original line
                # uses and the current translation contains must survive the rewording.
                lost = [dst for src, dst in terms if src in seg["text"].lower()
                        and plain(dst) in plain(current) and plain(dst) not in plain(reply)]
                if lost:
                    log.info("[%s] rejected (dropped glossary term %s): %s", seg["id"], lost, reply)
                    user += f"\nA previous shorter version dropped {', '.join(lost)}; keep it."
                    continue
                # Meaning guard: a shorter line must not lose information. Back-translate
                # it in context and reject it if anything is missing or changed.
                ok, problem, back = check_line(llm, names, segs, idx, reply, data["source_language"])
                if not ok:
                    log.info("[%s] rejected (meaning lost: %s): %s | back: %s", seg["id"], problem, reply, back)
                    user += f"\nA previous shorter version lost information ({problem}); keep that information."
                    continue
                best = reply
                break
            if best:
                seg.setdefault("long_translation", current)
                seg["translation"] = best
                log.info("[%s] %d -> %d chars: %s", seg["id"], len(current), len(best), best)
            else:
                log.warning("[%s] could not shorten safely; keeping: %s", seg["id"], current)
    finally:
        llm.unload()
    write_json(args.translation, data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
