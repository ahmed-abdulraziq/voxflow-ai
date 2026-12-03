"""Check a translation for meaning errors, and fix the lines that fail.

    python workers\\check_translation.py --translation translation_ar.json [--glossary g.txt]

1. back-translate: target -> source language, literally (numbered lines);
2. judge: compare each original line with its back-translation (same language,
   which is far easier for a mid-size model than judging across languages)
   and report missing / added / changed information;
3. fix: re-translate each failing line, telling the model what was wrong;
   re-check it; keep the fix only if it passes.
Results go into the translation file: seg["check"] = {ok, problem, back_translation, fixed}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import setup_logging, write_json  # noqa: E402
from translate_worker import (  # noqa: E402
    DEFAULT_MODEL, LANG_NAMES, TARGET_STYLE, Ollama, OllamaError, numbered,
    parse_numbered, read_user_glossary, script_ok,
)

log = setup_logging("check")
CHECK_BATCH = 15

BACK_SYSTEM = """Translate each numbered {target_name} line into {source_name}, as literally as possible.
Do not fix, improve, complete or guess: if a line is garbled or missing words, translate exactly what is there.
Arabic is written without diacritics, so some words are ambiguous (for example "تقوله" can mean "you say it" or "it (feminine) says it"; "يعرف" can be active or passive). Choose the reading that fits the grammar of the line and the surrounding lines.
List items that continue a sentence such as "سيتمكن المتعلمون" and start with "من" + verbal noun (e.g. "من فهم", "من تحديد") mean "to understand", "to identify": there "من" is the preposition, not "who".
Lines may be parts of one sentence. Output the same numbers, one line each, as `N. translation`. Output only the lines."""

JUDGE_SYSTEM = """You check a {source_name}->{target_name} course translation. For each number you get the ORIGINAL line and a literal BACK-TRANSLATION of the {target_name} line.
A line FAILS only if information is missing, added, or changed (wrong meaning, wrong subject or person, wrong term, garbled or ungrammatical phrase).
Ignore differences in wording, word order, punctuation and style. Lines can be fragments that continue the previous or next line: judge them in context, and do not fail a fragment for being a fragment.
Answer for every number."""

FIX_SYSTEM = """You are an expert {source_name}-to-{target_name} translator writing voice-over lines for an educational video.
Rewrite the {target_name} translation of ONE line so it fixes the problem described, keeps the complete meaning of the original, sounds natural in {target_style}, and fits with the lines around it (it may be part of a sentence).
Match the grammatical form of the neighbouring translated lines: if they are items of one list that continue an introducing sentence, start this line the same way they do (same particle, verb form or verbal noun pattern).
Use these terms exactly: {glossary}
Write numbers as words. Output only the corrected {target_name} line."""


def back_translate(llm, names, texts_target, source):
    system = BACK_SYSTEM.format(**names)
    for attempt in range(3):
        try:
            return parse_numbered(llm.chat(system, numbered(texts_target), 0.0), len(texts_target), source)
        except (ValueError, OllamaError) as e:
            log.warning("Back-translation attempt %d failed: %s", attempt + 1, e)
    raise RuntimeError("Back-translation failed")


def judge(llm, names, originals, backs) -> list[dict]:
    keys = [str(i) for i in range(1, len(originals) + 1)]
    schema = {"type": "object", "properties": {"results": {"type": "object", "properties": {
        k: {"type": "object", "properties": {"ok": {"type": "boolean"}, "problem": {"type": "string"}},
            "required": ["ok", "problem"]} for k in keys}, "required": keys}}, "required": ["results"]}
    user = "\n".join(f"{k}. ORIGINAL: {o}\n   BACK-TRANSLATION: {b}" for k, o, b in zip(keys, originals, backs))
    for attempt in range(3):
        try:
            raw = llm.chat_json(JUDGE_SYSTEM.format(**names), user, schema)
            res = json.loads(raw)["results"]
            return [{"ok": bool(res[k]["ok"]), "problem": str(res[k].get("problem", "")).strip()} for k in keys]
        except (ValueError, KeyError, TypeError, OllamaError) as e:
            log.warning("Judge attempt %d failed: %s", attempt + 1, e)
    raise RuntimeError("Judge failed")


def check_line(llm, names, segs: list[dict], idx: int, candidate: str, source: str) -> tuple[bool, str, str]:
    """Check one candidate translation IN CONTEXT: back-translate it together with
    its neighbours (so ambiguous words are read correctly) and judge it against
    the original with the neighbours shown too. Returns (ok, problem, back)."""
    lo, hi = max(0, idx - 1), min(len(segs), idx + 2)
    texts = [candidate if j == idx else segs[j]["translation"] for j in range(lo, hi)]
    backs = back_translate(llm, names, texts, source)
    verdicts = judge(llm, names, [segs[j]["text"] for j in range(lo, hi)], backs)
    k = idx - lo
    return verdicts[k]["ok"], verdicts[k]["problem"], backs[k]


def list_lead_word(segs: list[dict], idx: int) -> str | None:
    """If the translated lines right before and after this one start with the same
    word (e.g. list items "من فهم…", "من تحديد…"), return that word."""
    def first(j):
        words = segs[j]["translation"].split() if 0 <= j < len(segs) else []
        return words[0] if words else None
    before, after = first(idx - 1), first(idx + 1)
    if before and before == after:
        return before
    # First or last item of a list: compare with the two items on the other side.
    if after is None and before and before == first(idx - 2):
        return before
    if before is None and after and after == first(idx + 2):
        return after
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--translation", required=True, type=Path)
    ap.add_argument("--glossary", type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--think", choices=["true", "false"], default=None)
    ap.add_argument("--fix-attempts", type=int, default=3)
    args = ap.parse_args()

    data = json.loads(args.translation.read_text(encoding="utf-8"))
    segs = data["segments"]
    source, target = data["source_language"], data["target_language"]
    names = {"source_name": LANG_NAMES[source], "target_name": LANG_NAMES[target]}
    glossary = data.get("glossary") or "\n".join(read_user_glossary(args.glossary).values())
    llm = Ollama(args.model, 4096, 300, None if args.think is None else args.think == "true")
    try:
        originals = [s["text"] for s in segs]
        backs, verdicts = [], []
        for lo in range(0, len(segs), CHECK_BATCH):  # long videos do not fit the context at once
            part = back_translate(llm, names, [s["translation"] for s in segs[lo:lo + CHECK_BATCH]], source)
            backs += part
            verdicts += judge(llm, names, originals[lo:lo + CHECK_BATCH], part)
        for s, b, v in zip(segs, backs, verdicts):
            s["check"] = {"ok": v["ok"], "problem": v["problem"], "back_translation": b, "fixed": False}
            if not v["ok"]:
                log.info("[%s] FAIL: %s | back: %s", s["id"], v["problem"], b)

        fix_system = FIX_SYSTEM.format(**names, target_style=TARGET_STYLE[target],
                                       glossary="; ".join(glossary.splitlines()) or "(none)")
        for idx, s in enumerate(segs):
            if s["check"]["ok"]:
                continue
            first_problem = s["check"]["problem"]
            for attempt in range(1, args.fix_attempts + 1):
                # Context: neighbours with their translations; the line itself is
                # shown WITHOUT its faulty translation on the first attempt, because
                # the model otherwise copies the wrong wording back (seen in tests).
                ctx = "\n".join(
                    f"   {segs[j]['text']}  =>  {segs[j]['translation']}" if j != idx
                    else f">> {segs[j]['text']}  =>  ???"
                    for j in range(max(0, idx - 2), min(len(segs), idx + 3)))
                user = (f"Context (original => translation; >> marks the line to translate):\n{ctx}\n\n"
                        f"Translate the >> line again from its ORIGINAL: {s['text']}\n"
                        f"A previous attempt was wrong because: {first_problem}")
                lead = list_lead_word(segs, idx)
                if lead:
                    user += (f"\nThe neighbouring lines are items of the same list and all start with "
                             f"\"{lead}\". This line MUST also start with \"{lead}\" in the same form.")
                if attempt > 1:
                    user += f"\nDo NOT write anything like this wrong translation: {s['translation']}"
                try:
                    cand = llm.chat(fix_system, user, 0.2 if attempt == 1 else 0.6
                                    ).strip().strip('"').splitlines()[0].strip()
                except (OllamaError, IndexError) as e:
                    log.warning("[%s] fix attempt %d failed: %s", s["id"], attempt, e)
                    continue
                if not script_ok(cand, target):
                    continue
                if lead and cand.split()[0] != lead:
                    log.info("[%s] fix %d rejected (does not start with '%s'): %s", s["id"], attempt, lead, cand)
                    continue
                ok, problem, back = check_line(llm, names, segs, idx, cand, source)
                log.info("[%s] fix %d: %s | back: %s | %s", s["id"], attempt, cand, back,
                         "OK" if ok else f"still failing: {problem}")
                if ok:
                    s["check"] = {"ok": True, "problem": "", "back_translation": back, "fixed": True,
                                  "previous": s["translation"], "previous_problem": s["check"]["problem"]}
                    s["translation"] = cand
                    break
    finally:
        llm.unload()
    failed = [s["id"] for s in segs if not s["check"]["ok"]]
    fixed = [s["id"] for s in segs if s["check"].get("fixed")]
    log.info("Checked %d lines: %d fixed %s, %d still flagged %s", len(segs), len(fixed), fixed, len(failed), failed)
    write_json(args.translation, data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
