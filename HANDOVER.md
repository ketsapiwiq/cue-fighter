# Handover: Beat This! → CUE-DETR → Mixxx DB

Date: 2026-12-03

## Goal

Re-cue every track under `~/Music/Mix` that has **no existing user hotcues/loops**
with the new pipeline:

```
Beat This! downbeats → CUE-DETR cue positions → bar-snapped → Mixxx SQLite
```

User-owned markers must be preserved.

## Current state

- Target list: **1139 tracks** with no user hotcues/loops.
- Beat This! sidecars: **1139 / 1139 complete** in `~/cue-detr-run/beatthis/`.
- Live Mixxx DB after erasing the bad CUE-DETR cues:
  - **188 tracks** still have hotcues (user markers + untouched)
  - **586 tracks / 2148 bad cues deleted**
- Mixxx is currently **OPEN**; close it before importing.
- Detection is **stopped**.
- `~/cue-detr-run/cues-v2/` contains only 3 partial JSON files from an aborted host run.
  Remove/recreate it before the Docker run.
- Docker image `cue-fighter-rocm:latest` exists but has a **broken CUDA torch**
  (`2.14.1+cu130`, `torch.cuda.is_available() == False`). Do not use it.
- A replacement image is being built as **`cue-fighter-rocm:bt`**.
  It must report torch `2.5.1+rocm6.2`, torchvision `0.20.1+rocm6.2`,
  torchaudio `2.5.1+rocm6.2`, and `cuda True` on the RX 6700 XT.
- PR: https://github.com/ketsapiwiq/cue-fighter/pull/1
  Branch: `feat/beatthis-docker-mixxx`

## Important files

Repo: `~/git/cue-fighter/`

- `make_beatthis_sidecars.py` — writes Beat This! sidecars
- `run_detr.py` — CUE-DETR runner with `--sidecars` / `--snap bar`
- `resnap_beatthis.py` — re-snap existing JSON to Beat This! downbeats
- `import_cues.py` — writes cue JSON into Mixxx DB
  (`position` is **samples**, not milliseconds)
- `Dockerfile` — ROCm image (use `cue-fighter-rocm:bt`)

Data:

- `~/cue-detr-run/Mix/` — host copy of the 1139 target audio files (6.8 GiB)
- `~/cue-detr-run/abs_targets.txt` — host absolute paths
- `~/cue-detr-run/abs_targets_docker.txt` — `/data/Mix/...` paths
- `~/cue-detr-run/beatthis/` — Beat This! sidecars
- `~/cue-detr-run/cues-final/` — old sensitivity 0.9 results (stale)
- `~/cue-detr-run/cues-v2/` — target output for the new 0.7 run

DB backups:

- `~/.mixxx/mixxxdb.sqlite.pre-cue-detr-20261203-184237` — before any CUE-DETR writes
- `~/.mixxx/mixxxdb.sqlite.pre-cue-detr-erase-20261203-201947` — after erasing bad cues

## Key findings

- There is **no `/2` or `2/3` time bug**. Raw CUE-DETR covers the full track.
- The “cues only in the first half” effect is from `sensitivity=0.9` + per-track
  min-max score normalization: one early peak dominates and later peaks fall
  below the threshold.
- Use **`-s 0.7`**. It adds late cues (e.g. Kanye 140.7/149.9 s,
  Oppidan 123.8 s, LATINCORE 96.8/119.9 s).
- Keep `--snap bar`, `--sidecars ~/cue-detr-run/beatthis`, `--max-cues 8`.

## Next steps

### 1. Finish the Docker build and verify GPU

```sh
ssh tomate
cd ~/git/cue-fighter
docker image inspect cue-fighter-rocm:bt --format '{{.Id}} {{.Size}}'
docker run --rm \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render \
  -e HSA_OVERRIDE_GFX_VERSION=10.3.0 \
  cue-fighter-rocm:bt -c \
  "import torch, torchvision, torchaudio; \
   print(torch.__version__, torchvision.__version__, torchaudio.__version__, torch.cuda.is_available())"
```

Expected: torch `2.5.1+rocm6.2`, torchvision `0.20.1+rocm6.2`,
torchaudio `2.5.1+rocm6.2`, `True`.

### 2. Start the full Docker run (0.7 sensitivity)

```sh
ssh tomate
cd ~/git/cue-fighter
rm -rf ~/cue-detr-run/cues-v2
mkdir -p ~/cue-detr-run/cues-v2
docker volume create cuefighter-hf
docker volume create cuefighter-torch
docker run -d --name cue-fighter-detr-v2 \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render \
  --ipc=host --shm-size=8g \
  -e HSA_OVERRIDE_GFX_VERSION=10.3.0 \
  -v /home/hadrien/cue-detr-run/Mix:/data/Mix:ro \
  -v /home/hadrien/cue-detr-run/beatthis:/data/beatthis:ro \
  -v /home/hadrien/cue-detr-run/cues-v2:/data/cues-v2 \
  -v /home/hadrien/cue-detr-run/abs_targets_docker.txt:/data/abs_targets.txt:ro \
  -v cuefighter-hf:/root/.cache/huggingface \
  -v cuefighter-torch:/root/.cache/torch \
  cue-fighter-rocm:bt \
  /app/run_detr.py /data/abs_targets.txt \
    --root /data/Mix --outdir /data/cues-v2 \
    --sidecars /data/beatthis --snap bar --max-cues 8 -s 0.7
docker logs -f cue-fighter-detr-v2
```

### 3. Auto-import while Mixxx is closed

Prepared script: `~/cue-detr-run/auto_import_v2.sh`

```sh
ssh tomate '~/cue-detr-run/auto_import_v2.sh'
```

It:
- rsyncs `cues-v2` back to the local host (`patate`)
- imports only new JSONs
- defers if Mixxx is open
- skips tracks that already had user cues
- backs up the DB before each import

Import script: `~/git/cue-fighter/import_cues.py`

### 4. Space management

After `cue-fighter-rocm:bt` works and the run is complete:

```sh
# remove the broken old image
docker rmi cue-fighter-rocm:latest

# remove build cache
docker builder prune -f

# remove host venv + caches (Docker has its own copies)
rm -rf ~/git/cue-fighter/.venv ~/.cache/torch ~/.cache/huggingface

# only after cues-v2 is complete and imported:
rm -rf ~/cue-detr-run/Mix
```

Do **not** remove `~/cue-detr-run/beatthis`, `abs_targets*.txt`, or the DB backups.

## Verification

```sh
sqlite3 -readonly ~/.mixxx/mixxxdb.sqlite <<'SQL'
select count(distinct l.id) tracks,
       count(*) cues
from cues c
join library l on l.id=c.track_id
join track_locations tl on tl.id=l.location
where tl.location like '/home/hadrien/Music/Mix/%'
  and c.type=1 and c.hotcue>=0;
SQL
```

Note: Mixxx stores `cues.position` in **engine samples** = frames × channels
(`2 * frames` for stereo), so `seconds = position / (library.samplerate * channels)`.
This is authoritative from Mixxx's own DAO: `cuedao.cpp` reads with
`FramePos::fromEngineSamplePosMaybeInvalid(...)` and writes with
`toEngineSamplePosMaybeInvalid()`, while `length` is bound as
`getLengthFrames() * kEngineChannelOutputCount`. Writing frames (×1) puts every
cue at half its true time, and Mixxx then exports the file's Serato `CUE` ms
halved as well — the exact symptom where an OUTRO at 162.6 s showed at 1:21.
