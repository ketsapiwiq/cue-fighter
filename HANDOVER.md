# Handover: Beat This! → CUE-DETR → Mixxx DB

Date: 2026-12-03

## Goal

Re-cue every track under `~/Music/Mix` that has **no existing user hotcues/loops**
with the new pipeline:

```
Beat This! downbeats → CUE-DETR cue positions → bar-snapped → Mixxx SQLite
```

User-owned markers must be preserved.

## Current state (2026-12-03, complete)

- **Whole library detected**: 1511 audio files, **1511 / 1511** Beat This!
  sidecars and **1511 / 1511** cue JSONs in `~/cue-detr-run/` (run on the GPU
  host: torch `2.5.1+rocm6.2`, `cuda True`).
- Mixxx DB (patate): **1511 tracks with cues, 9558 cues**; 1118 exactly match the
  corrected JSON, **0 out-of-range**, **0 baseline user rows lost**, integrity
  `ok`. The 4 short edits that previously failed now have in-range cues.
- **386 tracks with genuine user cues were skipped** by the `--pre-backup`
  guard; only rows matching our DETR signature are ever replaced.
- Legacy Serato / Mixed In Key cue tags scrubbed from **91 files** (payload
  backup in `~/cue-detr-run/tag-backup/`).
- Docker image `cue-fighter-rocm:bt` verified on the RX 6700 XT
  (torch/torchvision/torchaudio `2.5.1+rocm6.2`, `cuda True`).
- PR: https://github.com/ketsapiwiq/cue-fighter/pull/2
  Branch: `feat/cue-detr-v3-bar-snap`

## Important files

Repo: `~/git/cue-fighter/`

- `make_beatthis_sidecars.py` — writes Beat This! sidecars
- `run_detr.py` — CUE-DETR runner with `--sidecars` / `--snap bar`
- `resnap_beatthis.py` — re-snap existing JSON to Beat This! downbeats
- `import_cues.py` — writes cue JSON into Mixxx DB
  (`position` is **samples**, not milliseconds)
- `Dockerfile` — ROCm image (use `cue-fighter-rocm:bt`)

Data:

- `~/cue-detr-run/Mix/` — host copy of all 1511 audio files
- `~/cue-detr-run/all_targets_host.txt` — host absolute paths
- `~/cue-detr-run/abs_targets_docker.txt` — `/data/Mix/...` paths
- `~/cue-detr-run/beatthis/` — Beat This! sidecars (1511)
- `~/cue-detr-run/cues-v3/` — current 0.7 / bar-snap results (1511)
- `~/cue-detr-run/run_all_v4.sh` — sidecars + detection driver (resumable)
- `~/cue-detr-run/cues-final/`, `cues-v2/` — older runs (stale)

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
