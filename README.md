# VoxFlow: local video dubbing with the speaker's cloned voice

Upload a course video, pick **Arabic** or **English**, and get a dubbed audio
track in the original speaker's voice, exactly as long as the video. It's ready
to use as an HLS alternate audio rendition. Everything runs locally.

| Stage | Model / tool | Runs in |
|---|---|---|
| Speech to text (word timestamps) | Whisper large-v3-turbo (faster-whisper, int8_float16) | `envs/stt` |
| Translation, meaning check, rewording | Qwen3-8B Q4_K_M via Ollama (thinking off) | Ollama |
| Voice cloning TTS | SILMA TTS v1 (150M, F5-TTS based) + CATT diacritics | `envs/tts` |
| Listen-back check | Whisper again, word by word | `envs/stt` |
| Audio / video | FFmpeg | system |

Each stage is a separate process, so only one model is in GPU memory at a time.
This fits an RTX 3050 6 GB, and VRAM goes back to 0 between stages.

## Start the web app

```powershell
cd C:\laragon\www\voxflow-ai
envs\stt\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8765
```

Then open http://localhost:8765. Ollama is started automatically if it isn't running.

On the page you can:
1. Drop a video (mp4, mov, mkv, webm, avi, m4v, or audio files), up to 4 GB.
2. Choose **العربية** or **English**.
3. Optionally paste a course glossary, one `source term = target term` per line.
   These terms are always used as written, and rewording is never allowed to drop them.
4. Follow the stage and progress. Jobs run one at a time, in upload order.
5. When it's done: watch the preview (original video + dub), download the
   **M4A (AAC, for HLS)** or the WAV master, and read the line-by-line report.
   Lines that need a human look are highlighted.

If the video is already in the chosen language, the original audio is exported unchanged.

## Command line

```powershell
envs\stt\Scripts\python.exe dub.py --video lesson.mp4 --targets ar --glossary glossaries\course.ar.txt
```

Useful options: `--llm` (any Ollama model, e.g. a larger one on a bigger GPU),
`--nfe-step 64` (slower, better TTS), `--tts-attempts`, `--shorten-rounds`,
`--no-check`, `--no-shorten`. Run `dub.py --help` for the full list.

To correct a translation by hand, edit `data/jobs/<id>/translation_ar.json` and pass a copy of
it with `--translation`: translating is skipped and only the voice is generated again.

## How quality is protected

- **Whole sentences:** Whisper's fragments are joined into sentences before translation.
- **Short pieces:** long lines are spoken in pieces, cut at natural pauses; only a failed piece is redone.
- **Glossary:** your course terms are always used. For videos too long for one request,
  the model also builds a list of recurring terms to stay consistent.
- **Meaning check:** every line is back-translated (in context) and compared with
  the original. Lines that lost or changed information are re-translated and re-checked.
- **Natural pace:** each line is generated at natural speed (from a calm reference,
  and never faster than `MAX_CHARS_PER_SEC`, or SILMA swallows words), then fitted on the
  timeline. It may start up to 1 s early into silence, run up to 0.6 s into the
  next line's slot when the lines after it have room to absorb the delay, or be
  sped up by at most 20%.
- **Rewording:** a line that still doesn't fit is reworded shorter, at most 2 rounds.
  Rewording is rejected if it drops a term from your glossary (hard check; the
  model's own terms may be reworded shorter) or if the
  back-translation shows lost information. If no safe rewording exists, the full
  line is kept and sped up (and flagged), because information is never dropped.
- **Listen-back:** Whisper transcribes every generated line, word by word. Any
  wrong, missing or extra word means the line is regenerated (up to 3 takes,
  keeping the best), each take slower than the last.
- **Report:** `data/jobs/<id>/report_<lang>.json` (also shown in the page) lists
  anything that still needs a human: failed speech check, untranslatable line,
  speed-up above 20%.

- **Pronunciation:** CATT adds tashkeel, then `pronunciation/ar.txt` fixes words
  CATT gets wrong (Whisper can't hear tashkeel, so the listen-back can't catch them).
  `[always]` words are always fixed; `[command]` imperatives (انْتَقِلْ، اسْتَخْدِمْ…)
  only at the start of a sentence or clause, after ثم, or with و/ف attached, since
  CATT often reads them as the past tense. Arabic glossary terms written with
  tashkeel (`sender = المُرسِل`) are pronounced as written. Edit the list freely;
  `Pronunciation fixes:` lines in `dub.log` show what changed.

Not covered automatically: tashkeel mistakes not in the list, a sentence that
starts with a real past-tense verb from the `[command]` list (it is read as a
command), and stylistic preferences. Listen to the preview before publishing.

## Output files (per job)

`data/jobs/<id>/output/`
- `<id>.<lang>.m4a`: AAC 192k, 48 kHz stereo, same duration as the source (for HLS)
- `<id>.<lang>.wav`: 48 kHz stereo PCM master
- `<id>.<lang>.preview.mp4`: source video + dubbed audio

Example HLS packaging of the dubbed track:
```powershell
ffmpeg -i lesson.ar.m4a -c:a copy -f hls -hls_time 6 -hls_playlist_type vod -hls_segment_filename audio_ar_%03d.aac audio_ar.m3u8
```

## Install notes (this machine)

- Python 3.11 is managed by `uv`. On a network that inspects TLS, use `--native-tls`
  (or `UV_NATIVE_TLS=1`) and `truststore` (already used in code).
- `envs/stt`: `requirements/stt.txt` + `requirements/web.txt` (no PyTorch; CUDA libs from NVIDIA wheels).
- `envs/tts`: PyTorch 2.8.0+cu126 (driver 560.94 supports CUDA ≤ 12.6) +
  `requirements/tts.txt`, then `silma-tts==1.0.5 --no-deps` (its nemo/pynini
  dependency doesn't build on Windows; the worker stubs it and spells numbers itself).
  Pin torch with `-c requirements/tts-constraints-gpu.txt`, or other packages will
  pull a newer torch.
- Large downloads: use `scripts/download_resume.ps1` (resumes, checks SHA256).
- Models: `models/whisper-large-v3-turbo`, `models/silma-tts`, `models/hf` (vocoder),
  and Ollama's own store (`qwen3:8b-q4_K_M`).

## Moving to a bigger server

Same code. Change only `--llm` to a stronger Ollama model, raise `--nfe-step`, and
install PyTorch for that server's CUDA version. On Linux the `Scripts\python.exe`
paths in `dub.py` / `app/server.py` become `bin/python`.
