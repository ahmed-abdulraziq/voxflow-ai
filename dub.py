"""VoxFlow: dub a video into other languages with the speaker's cloned voice.

    envs\\stt\\Scripts\\python.exe dub.py --video lesson.mp4 --targets ar [--glossary glossaries\\course.ar.txt]

Stages (each in its own process, so only one model is ever in GPU memory):
  1. ffmpeg      extract audio
  2. Whisper     transcript with word timestamps                  (envs/stt)
  3. reference   pick 3.5-7.4 s of clean speech for voice cloning
  4. Qwen3       translate, per target language                    (Ollama)
  5. SILMA       speak each line in the cloned voice, natural pace (envs/tts)
  6. Whisper     listen back to every line; regenerate failures     (envs/stt)
  7. plan        fit lines on the timeline; reword lines that are too long
  8. assemble    place lines, keep intro/outro music, export WAV + M4A

Output: data/jobs/<name>/output/<name>.<lang>.m4a (same length as the video)
        data/jobs/<name>/report_<lang>.json (quality report per line)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "workers"))
from assemble import MAX_SPEEDUP, plan_timeline  # noqa: E402
from common import setup_logging, write_json  # noqa: E402
from sentences import merge_sentences, pause_after, split_speech  # noqa: E402

log = setup_logging("dub")

PY = {
    "stt": ROOT / "envs" / "stt" / "Scripts" / "python.exe",
    "tts": ROOT / "envs" / "tts" / "Scripts" / "python.exe",
}
W = ROOT / "workers"
REF_MIN, REF_MAX, REF_IDEAL = 3.5, 7.4, 6.0
# The cloned voice copies the reference's speed, and a fast one makes SILMA swallow
# words, so references above this rate (letters per second) are avoided.
REF_CALM_RATE = {"en": 15.0, "ar": 11.0}
RETRY_PACE = (1.0, 0.9, 0.82)  # speaking speed of take 1, 2, 3+: failed lines are retried slower


STATUS: dict = {"file": None}


def set_status(stage: str, progress: int | None = None, **extra) -> None:
    """Write data/jobs/<name>/status.json so the web UI can show progress."""
    if not STATUS["file"]:
        return
    if progress is not None:
        STATUS["progress"] = progress
    STATUS.update(stage=stage, updated=time.time(), **extra)
    try:
        write_json(STATUS["file"], {k: v for k, v in STATUS.items() if k != "file"})
    except OSError as e:  # progress display must never break a job
        log.warning("Could not update status file: %s", e)


def ensure_ollama() -> None:
    """Start the local Ollama server if it is not running."""
    import urllib.request

    def up() -> bool:
        try:
            urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2)
            return True
        except Exception:
            return False

    if up():
        return
    exe = Path.home() / "AppData/Local/Programs/Ollama/ollama.exe"
    log.info("Starting Ollama server")
    subprocess.Popen([str(exe), "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for _ in range(60):
        if up():
            return
        time.sleep(0.5)
    raise RuntimeError("Ollama server did not start")


def make_preview(video: Path, audio: Path, out_mp4: Path) -> None:
    """Original video + dubbed audio, for checking sync by eye."""
    try:
        ffmpeg("-i", video, "-i", audio, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
               "-c:a", "copy", "-shortest", "-movflags", "+faststart", out_mp4)
    except subprocess.CalledProcessError:  # video codec not allowed in MP4: re-encode
        ffmpeg("-i", video, "-i", audio, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "23", "-c:a", "copy", "-shortest",
               "-movflags", "+faststart", out_mp4)


def run_stage(name: str, cmd: list, timeout: float, ok_codes=(0,), progress: int | None = None) -> int:
    log.info("== %s", name)
    set_status(name, progress)
    t0 = time.perf_counter()
    try:
        # UTF-8 output: libraries print emoji/Arabic (CATT prints "✅ Loaded"), which
        # crashes on a Windows cp1252 console when dub.py is run from the command line.
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        code = subprocess.run([str(c) for c in cmd], timeout=timeout, env=env).returncode
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Stage '{name}' timed out after {timeout:.0f}s") from None
    if code not in ok_codes:
        raise RuntimeError(f"Stage '{name}' failed with exit code {code}")
    log.info("== %s done in %.1fs", name, time.perf_counter() - t0)
    return code


def ffmpeg(*args) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pick_reference(transcript: dict, original: Path, out_wav: Path) -> dict:
    """Choose 1-3 consecutive whole segments (natural sentence boundaries) that
    together last REF_MIN..REF_MAX seconds, spoken calmly, with the most confident words."""
    segs = transcript["segments"]
    calm = REF_CALM_RATE.get(transcript["language"], 15.0)
    best = None
    for i in range(len(segs)):
        for j in range(i, min(i + 3, len(segs))):
            group = segs[i:j + 1]
            if any(group[k + 1]["start"] - group[k]["end"] > 0.8 for k in range(len(group) - 1)):
                break
            span = group[-1]["end"] - group[0]["start"]
            if span > REF_MAX:
                break
            if span < REF_MIN:
                continue
            probs = [w["prob"] for s in group for w in s["words"]]
            score = sum(probs) / len(probs) - 0.03 * abs(span - REF_IDEAL)
            rate = len(" ".join(s["text"] for s in group)) / span
            score -= 0.02 * max(0.0, rate - calm)
            if best is None or score > best[0]:
                best = (score, group)
    if best is None:
        raise RuntimeError("No 3.5-7.4 s stretch of clear speech found for voice cloning")
    group = best[1]
    start, end = max(0.0, group[0]["start"] - 0.05), group[-1]["end"] + 0.1
    ffmpeg("-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", original,
           "-ac", 1, "-ar", 24000, "-c:a", "pcm_s16le", out_wav)
    text = " ".join(s["text"] for s in group)
    log.info("Reference voice: %.2f-%.2fs (%.1fs): %s", start, end, end - start, text)
    return {"file": str(out_wav), "start": start, "end": end, "text": text}


class Speaker:
    """Runs SILMA + Whisper verification rounds and keeps the best take per line."""

    def __init__(self, job: Path, target: str, ref: dict, args):
        self.job, self.target, self.ref, self.args = job, target, ref, args
        self.clips = job / f"clips_{target}"
        self.best: dict[int, dict] = {}
        self.rounds = 0

    def forget(self, ids) -> None:
        for i in ids:
            self.best.pop(i, None)

    def speak_and_verify(self, texts: dict[int, str], label: str) -> list[int]:
        """Generate + verify the given lines. Long lines are spoken in pieces, and only
        the pieces that fail are retried (slower, with a new seed).
        Returns the ids that never passed (their best take is still kept)."""
        # Piece key = line id * 100 + piece number: the workers only see plain integer ids.
        pieces, first_word = {}, {}
        for i, t in texts.items():
            count = 0
            for k, p in enumerate(split_speech(t)):
                pieces[i * 100 + k], first_word[i * 100 + k] = p, count
                count += len(p.split())
        # A piece cut mid-sentence gets a comma, so the voice does not drop as if the sentence ended.
        mark = "،" if self.target == "ar" else ","
        comma = lambda i: mark if i + 1 in pieces and not pause_after(pieces[i]) else ""  # noqa: E731
        takes_by_piece: dict[int, dict] = {}
        pending = sorted(pieces)
        for attempt in range(1, self.args.tts_attempts + 1):
            if not pending:
                break
            self.rounds += 1
            tag = f"{label}_try{attempt}"
            manifest = self.clips / f"manifest_{tag}.json"
            tts_job = self.job / f"tts_{self.target}_{tag}.json"
            write_json(tts_job, {
                "ref_audio": self.ref["file"], "ref_text": self.ref["text"],
                "out_dir": str(self.clips), "manifest": str(manifest),
                "glossary": str(self.args.glossary) if self.args.glossary else None,
                "items": [{"id": i, "text": pieces[i] + comma(i),
                           "line": " ".join(texts[i // 100].split()), "first_word": first_word[i],
                           "seed": 100000 * self.rounds + i,
                           "pace": RETRY_PACE[min(attempt, len(RETRY_PACE)) - 1],
                           "out_name": f"{i}_{tag}"} for i in pending],
            })
            base_pct = 35 if label == "r1" else 70
            run_stage(f"speak {self.target} {tag}: {len(pending)} piece(s) (SILMA)",
                      [PY["tts"], W / "tts_worker.py", "--job", tts_job,
                       "--nfe-step", self.args.nfe_step], self.args.timeout,
                      progress=base_pct + 6 * (attempt - 1))
            verify = self.clips / f"verify_{tag}.json"
            run_stage(f"listen back {tag} (Whisper)",
                      [PY["stt"], W / "verify_clips.py", "--manifest", manifest, "--out", verify,
                       "--threshold", self.args.verify_threshold], self.args.timeout, ok_codes=(0, 3),
                      progress=base_pct + 4 + 6 * (attempt - 1))
            takes = {m["id"]: m for m in load(manifest)["items"]}
            for v in load(verify)["items"]:
                cand = {**takes[v["id"]], "similarity": v["similarity"], "heard": v["heard"],
                        "word_errors": v["word_errors"], "mismatches": v["mismatches"],
                        "pass": v["pass"], "attempts": attempt}
                old = takes_by_piece.get(v["id"])
                rank = lambda t: (t["word_errors"], -t["similarity"])  # noqa: E731
                if old is None or rank(cand) < rank(old):
                    takes_by_piece[v["id"]] = cand
                else:
                    old["attempts"] = attempt
            pending = [i for i in pending if not takes_by_piece[i]["pass"]]
            if pending:
                log.warning("%d piece(s) did not pass yet: %s", len(pending), pending)
        for i in texts:
            self.best[i] = self.join_pieces(
                i, label, [takes_by_piece[k] for k in sorted(takes_by_piece) if k // 100 == i])
        return [i for i in texts if not self.best[i]["pass"]]

    def join_pieces(self, line_id: int, label: str, takes: list[dict]) -> dict:
        """One clip and one result per line."""
        if len(takes) == 1:
            return {**takes[0], "id": line_id}
        path = self.clips / f"line{line_id}_{label}.wav"
        with wave.open(str(path), "wb") as out:
            for n, t in enumerate(takes):
                with wave.open(t["file"], "rb") as w:
                    if n == 0:
                        out.setparams(w.getparams())
                    out.writeframes(w.readframes(w.getnframes()))
                    if n < len(takes) - 1:
                        silence = int(pause_after(t["text"]) * w.getframerate())
                        out.writeframes(bytes(silence * w.getsampwidth() * w.getnchannels()))
        with wave.open(str(path), "rb") as w:
            seconds = w.getnframes() / w.getframerate()
        return {"id": line_id, "file": str(path), "duration": round(seconds, 3),
                "text": " ".join(t["text"] for t in takes),
                "spoken_text": " ".join(t["spoken_text"] for t in takes),
                "heard": " ".join(t["heard"] for t in takes),
                "similarity": min(t["similarity"] for t in takes),
                "word_errors": sum(t["word_errors"] for t in takes),
                "mismatches": [m for t in takes for m in t["mismatches"]],
                "pass": all(t["pass"] for t in takes), "attempts": max(t["attempts"] for t in takes)}


def dub_language(target: str, job: Path, out: Path, name: str, transcript: dict,
                 tr_path: Path, orig: Path, ref: dict, args) -> dict:
    # Translate
    trans_path = job / f"translation_{target}.json"
    # Whole sentences, not Whisper's fragments: fragments translate into broken grammar.
    sentences = job / "sentences.json"
    write_json(sentences, {**transcript, "segments": merge_sentences(transcript["segments"])})
    cmd = [PY["stt"], W / "translate_worker.py", "--input", sentences, "--target", target,
           "--output", trans_path, "--model", args.llm]
    if args.llm_think:
        cmd += ["--think", args.llm_think]
    if args.review:
        cmd += ["--review"]
    if args.glossary:
        cmd += ["--glossary", args.glossary]
    ensure_ollama()
    if args.translation:
        shutil.copy(args.translation, trans_path)
    else:
        run_stage(f"translate -> {target} ({args.llm})", cmd, args.timeout, progress=12)

    # Meaning check: back-translate, judge, fix failing lines
    if not args.no_check and not args.translation:
        cmd = [PY["stt"], W / "check_translation.py", "--translation", trans_path, "--model", args.llm]
        if args.llm_think:
            cmd += ["--think", args.llm_think]
        if args.glossary:
            cmd += ["--glossary", args.glossary]
        run_stage(f"check translation ({target})", cmd, args.timeout, progress=22)

    # Speak every line at its natural pace, verify, retry
    translation = load(trans_path)
    texts = {s["id"]: s["translation"] for s in translation["segments"]}
    sp = Speaker(job, target, ref, args)
    sp.speak_and_verify(texts, "r1")

    # Fit on the timeline; reword lines that would need more than MAX_SPEEDUP.
    # Up to --shorten-rounds rounds: a line that still does not fit after one
    # rewording gets a second, stronger one.
    total = transcript["duration"]
    shortened: list[int] = []
    for rnd in range(1, (0 if args.no_shorten else args.shorten_rounds) + 1):
        plan = plan_timeline(translation["segments"], {i: b["duration"] for i, b in sp.best.items()}, total)
        too_long = [p for p in plan if not p["fits"]]
        if not too_long:
            break
        log.info("Rewording round %d: %d line(s) too long for their slot: %s",
                 rnd, len(too_long), [p["id"] for p in too_long])
        req = job / f"shorten_{target}_{rnd}.json"
        # Aim a bit below what is strictly needed; aim lower each round.
        margin = 0.95 if rnd == 1 else 0.85
        write_json(req, [{"id": p["id"], "ratio": round(p["needed_ratio"] * MAX_SPEEDUP * margin, 3)}
                         for p in too_long])
        cmd = [PY["stt"], W / "shorten_worker.py", "--translation", trans_path, "--requests", req,
               "--model", args.llm]
        if args.llm_think:
            cmd += ["--think", args.llm_think]
        run_stage(f"reword long lines ({target}, round {rnd})", cmd, args.timeout, progress=64)
        translation = load(trans_path)
        new_texts = {s["id"]: s["translation"] for s in translation["segments"]}
        changed = [i for i in new_texts if new_texts[i] != texts[i]]
        if not changed:
            log.warning("Rewording round %d changed nothing; stopping", rnd)
            break
        sp.forget(changed)
        sp.speak_and_verify({i: new_texts[i] for i in changed}, f"r{rnd + 1}")
        shortened = sorted(set(shortened) | set(changed))
        texts = new_texts

    # Assemble with the best take of every line
    write_json(job / f"best_takes_{target}.json", {"shortened": shortened, "best": sp.best})
    chosen = {i: {"file": b["file"], "duration": b["duration"]} for i, b in sp.best.items()}
    chosen_path = job / f"chosen_{target}.json"
    write_json(chosen_path, chosen)
    base = out / f"{name}.{target}"
    run_stage(f"assemble {target}", [PY["stt"], W / "assemble.py", "--original", orig,
                                     "--translation", trans_path, "--clips", chosen_path,
                                     "--out", base], args.timeout, progress=92)
    result = write_report(job, target, base, translation, sp.best, shortened, sp.rounds, args.llm)
    preview = out / f"{name}.{target}.preview.mp4"
    set_status(f"preview video ({target})", 96)
    make_preview(args.video, Path(result["m4a"]), preview)
    result["preview"] = str(preview)
    return result


def write_report(job: Path, target: str, base: Path, translation: dict, best: dict,
                 shortened: list, rounds: int, model: str) -> dict:
    """Per-line quality report; lines with any problem are listed as flagged."""
    m4a, wav = base.parent / f"{base.name}.m4a", base.parent / f"{base.name}.wav"
    timeline = load(base.parent / f"{base.name}.timeline.json")
    placed = {p["id"]: p for p in timeline["segments"]}
    lines = []
    for s in translation["segments"]:
        b, p = best[s["id"]], placed[s["id"]]
        flags = []
        if not b["pass"]:
            flags.append("speech check failed: " + ", ".join(
                f"'{m['expected']}' heard as '{m['heard']}'" for m in b.get("mismatches", [])))
        if s.get("check") and not s["check"].get("ok", True):
            flags.append(f"translation check: {s['check'].get('problem', '')}")
        if p["speed"] > MAX_SPEEDUP + 1e-6:
            flags.append(f"sped up {p['speed']:.2f}x")
        if p["overflow_seconds"] > 0:
            flags.append(f"runs {p['overflow_seconds']:.2f}s into next line")
        lines.append({"id": s["id"], "time": f"{s['start']:.2f}-{s['end']:.2f}", "source": s["text"],
                      "translation": s["translation"], "reworded": s["id"] in shortened,
                      "heard": b["heard"], "similarity": b["similarity"], "takes": b["attempts"],
                      "placed_at": p["start"], "speed": p["speed"], "flags": flags})
    flagged = [l for l in lines if l["flags"]]
    report = {"target": target, "model": model, "lines": len(lines), "flagged": len(flagged),
              "tts_rounds": rounds, "m4a": str(m4a), "details": lines}
    write_json(job / f"report_{target}.json", report)
    log.info("[%s] %d lines, %d flagged for review, %d TTS round(s)",
             target, len(lines), len(flagged), rounds)
    for l in flagged:
        log.warning("  line %s (%s): %s | %s", l["id"], l["time"], ", ".join(l["flags"]), l["translation"])
    return {"m4a": str(m4a), "wav": str(wav), "dubbed": True, "flagged": len(flagged)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--targets", nargs="+", choices=["ar", "en"], required=True)
    ap.add_argument("--name", help="job name (default: video file name)")
    ap.add_argument("--glossary", type=Path, help="course glossary (`source term = target term` per line)")
    # Qwen3-8B translated far better than Qwen3-4B in tests (2026-12-02); it is a
    # hybrid thinking model, so thinking is switched off for translation.
    ap.add_argument("--llm", default="qwen3:8b-q4_K_M", help="Ollama model for translation")
    ap.add_argument("--llm-think", choices=["true", "false"], default="false",
                    help="thinking mode for hybrid models (keep false for translation)")
    ap.add_argument("--translation", type=Path,
                    help="use this corrected translation_<lang>.json instead of translating")
    ap.add_argument("--review", action="store_true", help="add a translation self-review pass")
    ap.add_argument("--nfe-step", type=int, default=32, help="SILMA steps: 16 fast, 32 default, 64 best")
    ap.add_argument("--tts-attempts", type=int, default=3, help="takes per line until it passes the check")
    ap.add_argument("--verify-threshold", type=float, default=0.8)
    ap.add_argument("--no-shorten", action="store_true", help="do not reword lines that are too long")
    ap.add_argument("--shorten-rounds", type=int, default=2, help="max rewording rounds for long lines")
    ap.add_argument("--no-check", action="store_true", help="skip the back-translation meaning check")
    ap.add_argument("--timeout", type=float, default=3600, help="seconds per stage")
    args = ap.parse_args()

    name = args.name or args.video.stem
    job = ROOT / "data" / "jobs" / name
    out = job / "output"
    job.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    STATUS["file"] = job / "status.json"
    set_status("starting", 0, state="running", targets=args.targets, error=None)
    try:
        return run_job(args, name, job, out)
    except Exception as e:
        log.exception("Job failed")
        set_status("failed", state="failed", error=str(e))
        return 1


def run_job(args, name: str, job: Path, out: Path) -> int:
    t_start = time.perf_counter()
    set_status("extract audio", 2)
    log.info("== extract audio")
    a16, orig = job / "audio_16k.wav", job / "audio_original.wav"
    ffmpeg("-i", args.video, "-vn", "-ac", 1, "-ar", 16000, "-c:a", "pcm_s16le", a16)
    ffmpeg("-i", args.video, "-vn", "-c:a", "pcm_s16le", orig)

    tr_path = job / "transcript.json"
    run_stage("transcribe (Whisper)", [PY["stt"], W / "stt_worker.py", "--input", a16,
                                       "--output", tr_path], args.timeout, progress=5)
    transcript = load(tr_path)
    source = transcript["language"]
    set_status("pick reference voice", 10, source_language=source)
    ref = pick_reference(transcript, orig, job / "ref_voice.wav")

    results = {"name": name, "source_language": source, "reference": ref, "outputs": {}}
    for target in args.targets:
        if target == source:
            log.info("== %s is the original language: exporting the original audio", target)
            wav, m4a = out / f"{name}.{target}.wav", out / f"{name}.{target}.m4a"
            shutil.copy(orig, wav)
            ffmpeg("-i", orig, "-ac", 2, "-ar", 48000, "-c:a", "aac", "-b:a", "192k", m4a)
            results["outputs"][target] = {"m4a": str(m4a), "wav": str(wav), "dubbed": False}
            continue
        results["outputs"][target] = dub_language(target, job, out, name, transcript, tr_path, orig, ref, args)

    results["total_seconds"] = round(time.perf_counter() - t_start, 1)
    write_json(job / "result.json", results)
    set_status("done", 100, state="done")
    log.info("All done in %.1f min -> %s", results["total_seconds"] / 60, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
