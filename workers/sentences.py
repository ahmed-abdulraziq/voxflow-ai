"""Sentence handling (standard library only).

merge_sentences: Whisper cuts sentences into pieces; translating a piece on its own
gives broken grammar ("Consider face-to-face communication when" / "Requesting..."),
so pieces of one sentence are joined before translation.

split_speech: the opposite, for the voice: SILMA is reliable only on short texts, so a
long line is spoken in pieces, cut where a speaker would pause.
"""
from __future__ import annotations

import re

SENTENCE_END = re.compile(r"[.!?؟…][\"'»)\]]*$")
MAX_SENTENCE_SECONDS = 14.0
MAX_PAUSE = 1.0
ARABIC = re.compile(r"[؀-ۿ]")
TASHKEEL = re.compile(r"[ً-ْٰ]")
# Letters per piece. Arabic nearly doubles in length once tashkeel is added (SILMA's limit is 120).
PIECE_LIMIT = {"ar": 58, "en": 105}
# A pause before one of these words sounds natural.
PAUSE_BEFORE = set("أو ثم لكن ولكن بل التي الذي الذين حيث لأن عندما إذا كلما مثل مع من في إلى على عن بين "
                   "and or but which who that because when if with to from in for".split())


def merge_sentences(segments: list[dict]) -> list[dict]:
    out: list[dict] = []
    for s in segments:
        last = out[-1] if out else None
        if (last and not SENTENCE_END.search(last["text"]) and s["start"] - last["end"] <= MAX_PAUSE
                and s["end"] - last["start"] <= MAX_SENTENCE_SECONDS):
            last["text"] += " " + s["text"]
            last["end"] = s["end"]
        else:
            out.append({"id": len(out), "start": s["start"], "end": s["end"], "text": s["text"]})
    return out


def _cut_cost(before: str, after: str) -> float:
    """How bad a pause between these two words sounds."""
    if SENTENCE_END.search(before):
        return 0.0
    if before[-1] in "،,;؛:":
        return 0.3
    if before in PAUSE_BEFORE:
        return 8.0  # never leave "في" or "to" hanging
    return 2.0 if after in PAUSE_BEFORE or after.startswith("وال") else 4.0


def split_speech(text: str) -> list[str]:
    """Split into pieces of at most PIECE_LIMIT letters with the most natural pauses."""
    words = text.split()
    limit = PIECE_LIMIT["ar" if ARABIC.search(text) else "en"]
    size = [len(TASHKEEL.sub("", w)) + 1 for w in words]
    if not words or sum(size) - 1 <= limit:
        return [" ".join(words)]
    best: list[tuple[float, int]] = [(0.0, 0)]  # best[j] = (cost, start of the last piece) for words[:j]
    for j in range(1, len(words) + 1):
        options = []
        length = -1
        for i in range(j - 1, -1, -1):
            length += size[i]
            if length > limit and i < j - 1:
                break
            cost = best[i][0] + 1.0 + 3.0 * max(0.0, 1 - length / 18)  # few pieces, no orphan words
            if i:
                cost += _cut_cost(words[i - 1], words[i])
            options.append((cost, i))
        best.append(min(options))
    pieces, j = [], len(words)
    while j:
        i = best[j][1]
        pieces.insert(0, " ".join(words[i:j]))
        j = i
    return pieces


def pause_after(piece: str) -> float:
    """Seconds of silence between this piece and the next one."""
    return 0.3 if SENTENCE_END.search(piece) else 0.12 if piece[-1] in "،,;؛:" else 0.0
