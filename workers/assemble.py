"""Assemble the dubbed audio track for one language.

Places every generated clip at its segment's start time, keeps the original
audio where nobody is speaking (intro/outro music), matches the original
speech loudness, and writes a track exactly as long as the source:
  <name>.wav  (48 kHz stereo PCM, master)
  <name>.m4a  (AAC-LC, ready to package as an HLS audio rendition)

Needs numpy + ffmpeg only (runs in the STT environment).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import setup_logging, write_json  # noqa: E402

log = setup_logging("assemble")

SR = 48000
SPEECH_PAD = 0.15     # seconds of original muted around each spoken segment
MERGE_GAP = 1.0       # keep the original muted across pauses shorter than this
FADE = 0.2            # fade length when the original comes back in/out


MAX_LEAD = 1.0        # a line may start up to this much before the original line
GAP = 0.12            # minimum silence kept between two dubbed lines
MAX_SPEEDUP = 1.2     # above this, speeding up becomes noticeable -> rephrase instead
                      # (clips are spoken at a calm pace, so 1.2x is still normal speech)
HARD_SPEEDUP = 1.30   # last resort when even the rephrased line does not fit
MAX_LAG = 0.6         # a line may start up to this much after the original line,
                      # when the line before it needs the time and the lines after absorb it


def decode(path: Path | str, channels: int, tempo: float = 1.0) -> np.ndarray:
    """Decode any audio file to float32 at SR with ffmpeg -> (samples, channels).
    tempo > 1 speeds the audio up without changing the voice pitch (atempo)."""
    af = ["-af", f"atempo={tempo:.4f}"] if abs(tempo - 1.0) > 1e-3 else []
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), *af, "-f", "f32le", "-acodec", "pcm_f32le",
         "-ac", str(channels), "-ar", str(SR), "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(out, dtype=np.float32).reshape(-1, channels).copy()


def plan_timeline(segments: list[dict], durations: dict[int, float], total: float,
                  max_speedup: float = MAX_SPEEDUP) -> list[dict]:
    """Decide where each dubbed line goes and how much (if at all) to speed it up.

    Priority: 1) start exactly with the original line; 2) start earlier, into
    the silence before it (up to MAX_LEAD, never overlapping the previous dubbed
    line); 3) run into the next line's slot, pushing the next line back by up to
    MAX_LAG, but only as far as the following lines can absorb (their own slack,
    computed backwards from the end), so delays never pile up; 4) speed up by at
    most max_speedup. A line that still does not fit is marked fits=False with
    the ratio it would need (the caller rephrases it).
    """
    plan = []
    prev_end = -GAP  # no gap needed before the first line
    segs = sorted(segments, key=lambda s: s["start"])
    n = len(segs)
    # absorb[i]: how late line i may start and still let it and every later line
    # end in their slots (each line at natural speed).
    absorb = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        s = segs[i]
        nxt = segs[i + 1]["start"] if i + 1 < n else total
        room = nxt - 0.05 + absorb[i + 1] - s["start"] - durations[s["id"]]
        absorb[i] = min(MAX_LAG, max(0.0, room))
    for i, s in enumerate(segs):
        d = durations[s["id"]]
        nxt = segs[i + 1]["start"] if i + 1 < n else total
        earliest = max(prev_end + GAP, s["start"] - MAX_LEAD, 0.0)
        base = max(s["start"], earliest)  # later than the original only if the previous line ran on
        own_end = max(nxt - 0.05, base + 0.3)           # without delaying the next line
        latest_end = max(own_end + absorb[i + 1], base + 0.3)
        window = latest_end - earliest
        speed, fits = 1.0, True
        if base + d <= own_end:
            start = base
        elif d <= own_end - earliest:                     # start early, into silence
            start = own_end - d
        elif base + d <= latest_end:                      # push the next line back a little
            start = base
        elif d <= window:
            start = latest_end - d
        else:
            need = d / window
            fits = need <= max_speedup
            speed = min(need, max_speedup if fits else HARD_SPEEDUP)
            start = earliest
        end = start + d / speed
        plan.append({"id": s["id"], "orig_start": s["start"], "start": round(start, 3),
                     "end": round(end, 3), "speed": round(speed, 4), "fits": fits,
                     "needed_ratio": round(window / d, 3), "window": round(window, 3),
                     "clip_seconds": round(d, 3), "overflow_seconds": round(max(0.0, end - latest_end), 3)})
        prev_end = end
    return plan


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def speech_regions(segments: list[dict], total: float) -> list[tuple[float, float]]:
    regions: list[list[float]] = []
    for s in sorted(segments, key=lambda s: s["start"]):
        a, b = max(0.0, s["start"] - SPEECH_PAD), min(total, s["end"] + SPEECH_PAD)
        if regions and a - regions[-1][1] < MERGE_GAP:
            regions[-1][1] = max(regions[-1][1], b)
        else:
            regions.append([a, b])
    return [(a, b) for a, b in regions]


def background_gain(n: int, regions: list[tuple[float, float]]) -> np.ndarray:
    """1 outside speech, 0 inside, with short linear fades."""
    g = np.ones(n, dtype=np.float32)
    f = int(FADE * SR)
    for a, b in regions:
        ia, ib = int(a * SR), min(n, int(b * SR))
        g[ia:ib] = 0.0
        lo = max(0, ia - f)
        g[lo:ia] = np.minimum(g[lo:ia], np.linspace(1, 0, ia - lo, dtype=np.float32))
        hi = min(n, ib + f)
        g[ib:hi] = np.minimum(g[ib:hi], np.linspace(0, 1, hi - ib, dtype=np.float32))
    return g


def assemble(original_audio: Path, segments: list[dict], clips: dict[int, str],
             plan: list[dict], out_base: Path, aac_bitrate: str = "192k") -> dict:
    orig = decode(original_audio, 2)
    n = len(orig)
    total = n / SR
    regions = speech_regions(segments, total)

    voice = np.zeros(n, dtype=np.float32)
    for p in plan:
        clip = decode(clips[p["id"]], 1, tempo=p["speed"])[:, 0]
        start = int(round(p["start"] * SR))
        if not p["fits"]:
            log.warning("Line %s needed %.2fx speed; used %.2fx", p["id"], 1 / p["needed_ratio"], p["speed"])
        end = min(n, start + len(clip))
        voice[start:end] += clip[: end - start]
    report = plan

    # Match the dubbed voice loudness to the original speech loudness.
    in_speech = np.zeros(n, dtype=bool)
    for a, b in regions:
        in_speech[int(a * SR):int(b * SR)] = True
    target, current = rms(orig[in_speech].mean(axis=1)), rms(voice[voice != 0])
    if current > 0 and target > 0:
        voice *= target / current

    mix = orig * background_gain(n, regions)[:, None] + voice[:, None]
    peak = float(np.max(np.abs(mix))) if n else 0.0
    if peak > 0.98:  # simple safety: scale down instead of clipping
        mix *= 0.98 / peak

    out_base.parent.mkdir(parents=True, exist_ok=True)
    # Not with_suffix(): the base is "<name>.<lang>" and the language must stay in the name.
    wav, m4a = out_base.parent / f"{out_base.name}.wav", out_base.parent / f"{out_base.name}.m4a"
    pcm = (np.clip(mix, -1, 1) * 32767).astype("<i2").tobytes()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "2",
                    "-i", "-", str(wav)], input=pcm, check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "aac", "-b:a", aac_bitrate,
                    "-movflags", "+faststart", str(m4a)], check=True)
    log.info("Wrote %s and %s (%.3fs, same as source)", wav.name, m4a.name, total)
    return {"wav": str(wav), "m4a": str(m4a), "duration": round(total, 3),
            "speech_regions": regions, "segments": report}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--original", required=True, type=Path)
    ap.add_argument("--translation", required=True, type=Path)
    ap.add_argument("--clips", required=True, type=Path,
                    help='JSON {"<id>": {"file": ..., "duration": ...}} of the chosen clip per line')
    ap.add_argument("--out", required=True, type=Path, help="output path without extension")
    a = ap.parse_args()
    tr = json.loads(a.translation.read_text(encoding="utf-8"))
    chosen = {int(k): v for k, v in json.loads(a.clips.read_text(encoding="utf-8")).items()}
    total = len(decode(a.original, 1)) / SR
    plan = plan_timeline(tr["segments"], {k: v["duration"] for k, v in chosen.items()}, total,
                         max_speedup=HARD_SPEEDUP)
    res = assemble(a.original, tr["segments"], {k: v["file"] for k, v in chosen.items()}, plan, a.out)
    write_json(a.out.parent / f"{a.out.name}.timeline.json", res)
