"""Translation worker: translate a transcript JSON with a local LLM via Ollama.

Uses only the Python standard library (Ollama is a local HTTP server), so it can
run from any of the project's environments:

    python workers\\translate_worker.py --input transcript.json --target ar --output translation_ar.json

Passes, each validated:
  1. glossary  - the model picks the standard target-language term for each key
                 subject term, so terminology stays correct and consistent;
  2. translate - numbered lines in, numbered lines out (batches with context);
  3. review    - optional (--review): the model compares source and draft and
                 fixes mistakes. Off by default; it hurt quality with Qwen3 4B.
A reply with missing/duplicate/extra lines or the wrong script is rejected and
retried; a review that fails validation is dropped (the draft is kept).
The model is unloaded from the GPU at the end (keep_alive=0), so it never sits
in VRAM while Whisper or the TTS model runs.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROJECT_ROOT, log_vram, setup_logging, write_json  # noqa: E402

log = setup_logging("translate")

OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
PROMPTS = PROJECT_ROOT / "prompts"
LANG_NAMES = {"ar": "Arabic", "en": "English"}
TARGET_STYLE = {"ar": "Modern Standard Arabic (Fusha)", "en": "clear spoken English"}
GLOSSARY_MAX_CHARS = 12000
GLOSSARY_MAX_TERMS = 12
ARABIC_CHARS = re.compile(r"[؀-ۿ]")
LATIN_CHARS = re.compile(r"[A-Za-z]")
LINE_RE = re.compile(r"^\s*\[?(\d+)\]?\s*[.):\-]\s*(.*\S)\s*$")


class OllamaError(RuntimeError):
    pass


class Ollama:
    def __init__(self, model: str, num_ctx: int, timeout: float, think: bool | None):
        self.model, self.num_ctx, self.timeout, self.think = model, num_ctx, timeout, think

    def _post(self, path: str, payload: dict, timeout: float) -> dict:
        req = urllib.request.Request(
            OLLAMA_URL + path, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise OllamaError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')}") from e
        except urllib.error.URLError as e:
            raise OllamaError(f"Ollama is not reachable at {OLLAMA_URL}: {e.reason}") from e

    def chat(self, system: str, user: str, temperature: float) -> str:
        payload = {
            "model": self.model, "stream": False, "keep_alive": "5m",
            "options": {"temperature": temperature, "num_ctx": self.num_ctx},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.think is not None:  # only for hybrid thinking models (e.g. qwen3:8b)
            payload["think"] = self.think
        resp = self._post("/api/chat", payload, self.timeout)
        if resp.get("done_reason") == "length":
            raise ValueError("Reply was cut off by the context limit (num_ctx); use smaller batches")
        return resp.get("message", {}).get("content", "")

    def chat_json(self, system: str, user: str, schema: dict) -> str:
        """Chat with the reply constrained to a JSON schema (Ollama structured outputs)."""
        payload = {
            "model": self.model, "stream": False, "keep_alive": "5m", "format": schema,
            "options": {"temperature": 0.0, "num_ctx": self.num_ctx},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.think is not None:
            payload["think"] = self.think
        resp = self._post("/api/chat", payload, self.timeout)
        if resp.get("done_reason") == "length":
            raise ValueError("Reply was cut off by the context limit (num_ctx)")
        return resp.get("message", {}).get("content", "")

    def unload(self) -> None:
        try:
            self._post("/api/generate", {"model": self.model, "keep_alive": 0}, 60)
            log.info("Unloaded %s from memory", self.model)
        except OllamaError as e:
            log.warning("Could not unload %s: %s", self.model, e)


FOREIGN_LETTERS = re.compile(r"[^؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿A-Za-z0-9\s.,;:!?'\"()\-–—«»،؛؟%/&+]")


def script_ok(text: str, target: str) -> bool:
    """Reject lines written in the wrong language/script, or containing letters
    from any other script (seen: a Vietnamese word leaking into Arabic)."""
    if FOREIGN_LETTERS.search(text):
        return False
    ar = len(ARABIC_CHARS.findall(text))
    lat = len(LATIN_CHARS.findall(text))
    if target == "ar":
        return ar > 0 and ar >= lat  # English tech terms are allowed, but Arabic must dominate
    return lat > 0 and ar == 0


def parse_numbered(reply: str, n: int, target: str) -> list[str]:
    """Parse `N. text` lines into exactly n translations, in order.

    Small models sometimes garble a number inside right-to-left text (Qwen3 4B
    writes "11." as "1-"). So the lines are matched by position, and the reply
    is accepted only if it has exactly n numbered lines and at most one of them
    carries an unexpected number. Anything else (merged, split, missing or
    extra lines) is rejected and retried.
    """
    rows = [(int(m.group(1)), m.group(2).strip())
            for m in map(LINE_RE.match, reply.splitlines()) if m]
    if len(rows) != n:
        raise ValueError(f"Expected {n} numbered lines, got {len(rows)}")
    off = [i + 1 for i, (k, _) in enumerate(rows) if k != i + 1]
    if len(off) > 1:
        raise ValueError(f"Line numbers out of order at positions {off}")
    if off:
        log.info("Accepted line %d by position (model wrote number %d)", off[0], rows[off[0] - 1][0])
    # Drop a second, leaked number at the start of a line ("11. text").
    texts = [re.sub(r"^\s*\d+\s*[.):\-]\s*", "", t) for _, t in rows]
    bad =[i + 1 for i, t in enumerate(texts) if not script_ok(t, target)]
    if bad:
        raise ValueError(f"Wrong language/script on lines {bad}")
    return texts


def numbered(texts: list[str]) -> str:
    return "\n".join(f"{i}. {t}" for i, t in enumerate(texts, 1))


def read_user_glossary(path: Path | None) -> dict[str, str]:
    """A course glossary written by a person: `source term = target term` per line.
    These terms always win over the model's own choices."""
    if not path:
        return {}
    terms = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            src, dst = (p.strip() for p in line.split("=", 1))
            if src and dst:
                terms[src.lower()] = f"{src} = {dst}"
    return terms


def merge_glossaries(auto: str, user: dict[str, str]) -> str:
    """User terms first; drop model terms that the user glossary already covers."""
    lines = list(user.values())
    for line in auto.splitlines():
        src = line.split("=", 1)[0].strip().lower()
        if src and src not in user:
            lines.append(line)
    return "\n".join(lines)


def clean_glossary(lines: list[str], target: str) -> list[str]:
    """Drop entries whose target term is in the wrong script. Seen with qwen3:8b:
    `Courses tab = 탭 المسارات الدراسية` (Korean leaked in); the translator then
    copies that term and every line containing it fails validation."""
    kept = []
    for line in lines:
        src, _, dst = (p.strip() for p in line.partition("="))
        if src and dst and script_ok(dst, target):
            kept.append(f"{src} = {dst}")
        else:
            log.warning("Dropped glossary entry (wrong script or empty): %s", line)
    return kept


def recurring_terms(lines: list[str], text: str) -> list[str]:
    """Keep the terms the course really repeats. The glossary exists for consistency; the
    model also lists one-off words, often wrongly (`Regret = إحباط`), and the translator
    then has to use them."""
    text, seen, kept = text.lower(), set(), []
    for line in lines:
        src = line.split("=", 1)[0].strip().lower()
        if src not in seen and len(re.findall(rf"\b{re.escape(src)}", text)) >= 2:
            seen.add(src)
            kept.append(line)
    return kept[:GLOSSARY_MAX_TERMS]


def build_glossary(llm: Ollama, texts: list[str], names: dict, retries: int, target: str) -> str:
    full = " ".join(texts)
    if len(full) > GLOSSARY_MAX_CHARS:
        log.info("Glossary built from the first %d of %d characters", GLOSSARY_MAX_CHARS, len(full))
        full = full[:GLOSSARY_MAX_CHARS]
    system = (PROMPTS / "glossary.txt").read_text(encoding="utf-8").format(**names)
    for attempt in range(1, retries + 1):
        try:
            reply = llm.chat(system, full, temperature=0.1)
        except (ValueError, OllamaError) as e:
            log.warning("Glossary attempt %d failed: %s", attempt, e)
            continue
        lines = clean_glossary([l.strip(" -*\t") for l in reply.splitlines() if "=" in l], target)
        if lines:
            return "\n".join(recurring_terms(lines, full))
    log.warning("No glossary; translating without one")
    return ""


def translate_batch(llm: Ollama, system: str, texts: list[str], context: list[dict],
                    target: str) -> list[str]:
    user = ""
    if context:
        user += ("Previous lines, for context only (do not translate them again):\n"
                 + "\n".join(f"- {c['text']} => {c['translation']}" for c in context) + "\n\n")
    user += "Translate these lines:\n" + numbered(texts)
    reply = llm.chat(system, user, temperature=0.2)
    return parse_numbered(reply, len(texts), target)


def review_batch(llm: Ollama, system: str, texts: list[str], draft: list[str],
                 names: dict, target: str) -> list[str]:
    user = (f"{names['source_name'].upper()}:\n{numbered(texts)}\n\n"
            f"{names['target_name'].upper()} DRAFT:\n{numbered(draft)}")
    reply = llm.chat(system, user, temperature=0.0)
    return parse_numbered(reply, len(texts), target)


def with_retries(fn, retries: int, what: str):
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except (ValueError, OllamaError) as e:
            log.warning("%s attempt %d/%d failed: %s", what, attempt, retries, e)
            if isinstance(e, OllamaError) and "not reachable" in str(e):
                raise
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path, help="transcript JSON from stt_worker")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--target", required=True, choices=list(LANG_NAMES))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--think", choices=["true", "false"], default=None,
                    help="set for hybrid thinking models only (use false)")
    ap.add_argument("--batch-size", type=int, default=30, help="lines per request")
    ap.add_argument("--context", type=int, default=4, help="previous lines sent as context")
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=300, help="seconds per request")
    # Off by default: with Qwen3 4B the review pass made things worse as often
    # as better (tested 2026-12-01). Worth turning on with a larger model.
    ap.add_argument("--review", action="store_true", help="add a self-review pass")
    ap.add_argument("--glossary", type=Path, help="course glossary file (`source = target` per line)")
    ap.add_argument("--keep-loaded", action="store_true", help="do not unload the model at the end")
    args = ap.parse_args()

    transcript = json.loads(args.input.read_text(encoding="utf-8"))
    source, segments = transcript["language"], transcript["segments"]
    base = lambda s: {"id": s["id"], "start": s["start"], "end": s["end"], "text": s["text"]}  # noqa: E731

    if source == args.target:
        log.info("Source and target are both %s: copying the transcript text", source)
        done = [{**base(s), "translation": s["text"]} for s in segments]
        write_json(args.output, _result(transcript, args.target, "none (same language)", "", done, 0))
        return 0

    think = None if args.think is None else args.think == "true"
    llm = Ollama(args.model, args.num_ctx, args.timeout, think)
    names = {"source_name": LANG_NAMES[source], "target_name": LANG_NAMES[args.target]}
    log_vram(log, "before")
    t0 = time.perf_counter()
    done: list[dict] = []
    try:
        user_terms = read_user_glossary(args.glossary)
        # The model's own glossary keeps terms consistent between batches. A short video is
        # one batch, where it only does harm: a badly chosen term is forced on every line.
        auto = "" if len(segments) <= args.batch_size else build_glossary(
            llm, [s["text"] for s in segments], names, args.retries, args.target)
        glossary = merge_glossaries(auto, user_terms)
        log.info("Glossary:\n%s", glossary or "(none)")
        tr_template = (PROMPTS / "translate.txt").read_text(encoding="utf-8")
        tr_system = tr_template.format(
            **names, target_style=TARGET_STYLE[args.target], glossary=glossary or "(none)")
        # Last resort for a line that keeps failing: a bad glossary term can be the cause.
        tr_system_plain = tr_template.format(
            **names, target_style=TARGET_STYLE[args.target], glossary="(none)")
        rv_system = (PROMPTS / "review.txt").read_text(encoding="utf-8").format(
            **names, glossary_inline="; ".join(glossary.splitlines()) or "(none)")

        for i in range(0, len(segments), args.batch_size):
            batch = segments[i:i + args.batch_size]
            texts = [s["text"] for s in batch]
            ctx = done[-args.context:] if args.context else []

            draft = with_retries(lambda: translate_batch(llm, tr_system, texts, ctx, args.target),
                                 args.retries, "Translate")
            if draft is None:  # whole batch kept failing: go one line at a time
                log.warning("Batch at line %d failed, retrying line by line", i)
                draft = []
                for t in texts:
                    one = with_retries(lambda: translate_batch(llm, tr_system, [t], ctx, args.target),
                                       args.retries, "Translate (single)")
                    if one is None and glossary:
                        log.warning("Retrying without the glossary: %r", t)
                        one = with_retries(
                            lambda: translate_batch(llm, tr_system_plain, [t], ctx, args.target),
                            args.retries, "Translate (single, no glossary)")
                    if one is None:
                        raise RuntimeError(f"Could not translate: {t!r}")
                    draft.append(one[0])

            final = draft
            if args.review:
                reviewed = with_retries(
                    lambda: review_batch(llm, rv_system, texts, draft, names, args.target),
                    args.retries, "Review")
                if reviewed is None:
                    log.warning("Review failed validation; keeping the draft for this batch")
                else:
                    changed = sum(a != b for a, b in zip(draft, reviewed))
                    log.info("Review changed %d/%d lines", changed, len(texts))
                    final = reviewed

            for seg, d, f in zip(batch, draft, final):
                done.append({**base(seg), "draft": d, "translation": f})
            log.info("Translated %d/%d segments", len(done), len(segments))
        log_vram(log, "with model loaded")
    finally:
        if not args.keep_loaded:
            llm.unload()
    elapsed = time.perf_counter() - t0
    write_json(args.output, _result(transcript, args.target, args.model, glossary, done, elapsed,
                                    "\n".join(user_terms.values())))
    log.info("Wrote %s in %.1fs", args.output, elapsed)
    log_vram(log, "after unload")
    return 0


def _result(transcript, target, model, glossary, segments, elapsed, user_glossary="") -> dict:
    return {
        "source_language": transcript["language"],
        "target_language": target,
        "model": model,
        "glossary": glossary,
        "user_glossary": user_glossary,  # the course glossary: these terms are locked
        "duration": transcript["duration"],
        "translate_seconds": round(elapsed, 2),
        "segments": segments,
    }


if __name__ == "__main__":
    sys.exit(main())
