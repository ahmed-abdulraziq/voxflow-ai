"""VoxFlow web server: upload a video, pick the dubbing language, follow progress,
watch / download the result.

    envs\\stt\\Scripts\\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8765

Jobs run one at a time (the GPU holds one model at a time), each as a `dub.py`
subprocess. Everything a job produces lives in data/jobs/<job id>/.
"""
from __future__ import annotations

import json
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

ROOT = Path(__file__).resolve().parent.parent
JOBS = ROOT / "data" / "jobs"
UPLOADS = ROOT / "data" / "uploads"
PY = ROOT / "envs" / "stt" / "Scripts" / "python.exe"
STATIC = Path(__file__).resolve().parent / "static"

ALLOWED_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mp3", ".wav", ".m4a"}
MAX_BYTES = 4 * 1024**3          # 4 GB
TARGETS = {"ar": "العربية", "en": "English"}
JOB_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")

app = FastAPI(title="VoxFlow")
work: "queue.Queue[str]" = queue.Queue()
current: dict = {"id": None}


# ---------- job storage ----------

def job_dir(job_id: str) -> Path:
    if not JOB_ID.match(job_id):
        raise HTTPException(404, "Unknown job")
    d = JOBS / job_id
    if not (d / "meta.json").exists():
        raise HTTPException(404, "Unknown job")
    return d


def read_json(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, PermissionError):
        return None


def save_meta(d: Path, meta: dict) -> None:
    tmp = d / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    for attempt in range(50):  # Windows: rename fails while a reader has the file open
        try:
            tmp.replace(d / "meta.json")
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.05)


def job_summary(d: Path) -> dict:
    meta = read_json(d / "meta.json") or {}
    status = read_json(d / "status.json") or {}
    state = meta.get("state", "queued")
    if state == "running" and status.get("state") in ("done", "failed"):
        state = status["state"]
    out = {**meta, "state": state, "stage": status.get("stage"),
           "progress": 100 if state == "done" else status.get("progress", 0),
           "source_language": status.get("source_language"),
           "error": meta.get("error") or status.get("error")}
    if state == "queued":
        out["queue_position"] = list(work.queue).index(meta["id"]) + 1 if meta.get("id") in work.queue else None
    result = read_json(d / "result.json")
    if result:
        o = result["outputs"].get(meta.get("target"), {})
        out["result"] = {"dubbed": o.get("dubbed"), "flagged": o.get("flagged"),
                         "total_seconds": result.get("total_seconds"),
                         "files": {k: f"/api/jobs/{meta['id']}/files/{k}" for k in ("preview", "m4a", "wav")
                                   if o.get(k)}}
    return out


# ---------- worker ----------

def worker() -> None:
    while True:
        job_id = work.get()
        d = JOBS / job_id
        meta = read_json(d / "meta.json")
        if not meta:
            continue
        current["id"] = job_id
        meta.update(state="running", started=time.time())
        save_meta(d, meta)
        cmd = [str(PY), str(ROOT / "dub.py"), "--video", meta["video"], "--name", job_id,
               "--targets", meta["target"]]
        if (d / "glossary.txt").exists():
            cmd += ["--glossary", str(d / "glossary.txt")]
        with open(d / "dub.log", "w", encoding="utf-8") as logf:
            code = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT,
                                  env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"}).returncode
        status = read_json(d / "status.json") or {}
        meta.update(state="done" if code == 0 else "failed", finished=time.time())
        if code != 0:
            meta["error"] = status.get("error") or f"dub.py exited with code {code} (see dub.log)"
        save_meta(d, meta)
        current["id"] = None


@app.on_event("startup")
def startup() -> None:
    JOBS.mkdir(parents=True, exist_ok=True)
    UPLOADS.mkdir(parents=True, exist_ok=True)
    pending = []
    for d in JOBS.iterdir():
        meta = read_json(d / "meta.json")
        if not meta:
            continue
        if meta.get("state") == "running":  # the server stopped mid-job
            meta.update(state="failed", error="The server was restarted while this job was running")
            save_meta(d, meta)
        elif meta.get("state") == "queued":
            pending.append(meta)
    for meta in sorted(pending, key=lambda m: m["created"]):
        work.put(meta["id"])
    threading.Thread(target=worker, daemon=True).start()


# ---------- API ----------

@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...), target: str = Form(...),
                     glossary: str = Form("")) -> dict:
    if target not in TARGETS:
        raise HTTPException(400, "target must be 'ar' or 'en'")
    name = Path(file.filename or "video").name
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"Unsupported file type {ext or '(none)'}; allowed: {', '.join(sorted(ALLOWED_EXT))}")

    job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    up = UPLOADS / job_id
    up.mkdir(parents=True)
    video = up / f"input{ext}"
    size = 0
    with open(video, "wb") as f:
        while chunk := await file.read(8 * 1024 * 1024):
            size += len(chunk)
            if size > MAX_BYTES:
                f.close()
                shutil.rmtree(up, ignore_errors=True)
                raise HTTPException(413, f"File is larger than {MAX_BYTES // 1024**3} GB")
            f.write(chunk)

    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                            "stream=codec_type:format=duration", "-of", "json", str(video)],
                           capture_output=True, text=True)
    info = json.loads(probe.stdout or "{}") if probe.returncode == 0 else {}
    if not info.get("streams"):
        shutil.rmtree(up, ignore_errors=True)
        raise HTTPException(400, "The file has no readable audio track")
    duration = float(info.get("format", {}).get("duration", 0) or 0)

    d = JOBS / job_id
    d.mkdir(parents=True)
    if glossary.strip():
        (d / "glossary.txt").write_text(glossary.strip() + "\n", encoding="utf-8")
    meta = {"id": job_id, "filename": name, "video": str(video), "target": target,
            "duration": round(duration, 2), "size": size, "created": time.time(), "state": "queued"}
    save_meta(d, meta)
    work.put(job_id)
    return {"id": job_id}


@app.get("/api/jobs")
def list_jobs() -> list[dict]:
    jobs = [job_summary(d) for d in JOBS.iterdir() if (d / "meta.json").exists()]
    return sorted(jobs, key=lambda j: j.get("created", 0), reverse=True)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    return job_summary(job_dir(job_id))


@app.get("/api/jobs/{job_id}/report")
def get_report(job_id: str) -> dict:
    d = job_dir(job_id)
    meta = read_json(d / "meta.json")
    report = read_json(d / f"report_{meta['target']}.json")
    transcript = read_json(d / "transcript.json")
    return {"report": report,
            "transcript": [{"start": s["start"], "end": s["end"], "text": s["text"]}
                           for s in (transcript or {}).get("segments", [])]}


@app.get("/api/jobs/{job_id}/files/{kind}")
def get_file(job_id: str, kind: str):
    d = job_dir(job_id)
    meta = read_json(d / "meta.json")
    result = read_json(d / "result.json") or {}
    o = result.get("outputs", {}).get(meta["target"], {})
    if kind == "original":
        path = Path(meta["video"])
    elif kind in ("preview", "m4a", "wav") and o.get(kind):
        path = Path(o[kind])
    else:
        raise HTTPException(404, "Not available")
    if not path.exists():
        raise HTTPException(404, "File missing")
    stem = Path(meta["filename"]).stem
    names = {"preview": f"{stem}.{meta['target']}.preview.mp4", "m4a": f"{stem}.{meta['target']}.m4a",
             "wav": f"{stem}.{meta['target']}.wav", "original": meta["filename"]}
    return FileResponse(path, filename=names[kind])


@app.get("/api/system")
def system_status() -> dict:
    gpu = None
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        name, used, total, util = [x.strip() for x in q.stdout.strip().split(",")]
        gpu = {"name": name, "memory_used_mb": int(used), "memory_total_mb": int(total), "utilization": int(util)}
    except Exception:
        pass
    return {"gpu": gpu, "running_job": current["id"], "queued": len(work.queue)}
