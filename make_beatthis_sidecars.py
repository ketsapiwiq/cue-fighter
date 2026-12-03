#!/usr/bin/env python3
from pathlib import Path
import json, sys
import numpy as np
from beat_this.inference import File2Beats

root=Path("/home/hadrien/cue-detr-run/Mix")
outdir=Path("/home/hadrien/cue-detr-run/beatthis")
listfile=Path("/home/hadrien/cue-detr-run/abs_targets.txt")
outdir.mkdir(parents=True, exist_ok=True)
files=[Path(l) for l in listfile.read_text().splitlines() if l.strip()]
f2b=File2Beats(checkpoint_path="final0", device="cuda", dbn=False)
print(f"beatthis: {len(files)} tracks", flush=True)
failed=[]
for n,f in enumerate(files,1):
    rel=f.relative_to(root)
    out=outdir/(str(rel)+".beats.json")
    if out.exists() and out.stat().st_size>0: continue
    try:
        beats, downbeats = f2b(str(f))
        beats=list(map(float,beats)); downbeats=list(map(float,downbeats))
        if len(beats)>=2:
            bpm=float(60.0/np.median(np.diff(beats)))
        else:
            bpm=0.0
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps({"beats":beats,"downbeats":downbeats,"bpm":round(bpm,3),"meter":4},indent=1))
        print(f"[{n}/{len(files)}] {f.name}: {len(beats)} beats, {len(downbeats)} downbeats @ {bpm:.1f}bpm", flush=True)
    except Exception as e:
        print(f"skip {f}: {e}", file=sys.stderr, flush=True); failed.append(str(f))
print(f"done, failed={len(failed)}", flush=True)
