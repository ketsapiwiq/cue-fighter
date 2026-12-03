#!/usr/bin/env python3
"""Write Beat This! beat+downbeat sidecars (`<stem>.beats.json`) for a track list.

Same sidecar contract as `downbeats.py` (madmom), ({"beats","downbeats","bpm","meter"},
times in seconds), so `detect_cues.py --downbeats <dir>` and `run_detr.py --sidecars
<dir>` consume either source interchangeably. Beat This! is far lighter to install
than madmom (which needs its own py3.9 env) and runs on ROCm via torch.

Sidecar paths mirror the track path relative to `--root`, matching how
`run_detr.py` resolves them — so a flat list of absolute paths under one root
works as well as a nested tree.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from beat_this.inference import File2Beats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("listfile", type=Path, help="one audio path per line")
    ap.add_argument("--root", type=Path, required=True,
                    help="audio root; sidecar paths are relative to it")
    ap.add_argument("-o", "--outdir", type=Path, required=True, help="sidecar output dir")
    ap.add_argument("-c", "--checkpoint", default="final0")
    ap.add_argument("--device", default="cuda", help="cuda / cpu (default: cuda)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="keep non-empty sidecars already on disk (resumable runs)")
    args = ap.parse_args()

    files = [Path(line.strip()) for line in args.listfile.read_text().splitlines() if line.strip()]
    args.outdir.mkdir(parents=True, exist_ok=True)
    f2b = File2Beats(checkpoint_path=args.checkpoint, device=args.device, dbn=False)
    print(f"beatthis: {len(files)} tracks -> {args.outdir}", flush=True)

    failed = []
    written = skipped = 0
    for n, f in enumerate(files, 1):
        rel = f.relative_to(args.root)
        out = args.outdir / (str(rel) + ".beats.json")
        if args.skip_existing and out.exists() and out.stat().st_size > 0:
            skipped += 1
            continue
        try:
            beats, downbeats = f2b(str(f))
        except Exception as e:
            print(f"skip {f}: {e}", file=sys.stderr, flush=True)
            failed.append(str(f))
            continue
        beats = list(map(float, beats))
        downbeats = list(map(float, downbeats))
        bpm = float(60.0 / np.median(np.diff(beats))) if len(beats) >= 2 else 0.0
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"beats": beats, "downbeats": downbeats,
                                   "bpm": round(bpm, 3), "meter": 4}, indent=1))
        written += 1
        print(f"[{n}/{len(files)}] {f.name}: {len(beats)} beats, "
              f"{len(downbeats)} downbeats @ {bpm:.1f}bpm", flush=True)

    print(f"done: {written} written, {skipped} skipped, {len(failed)} failed", flush=True)
    if failed:
        for name in failed:
            print(f"  {name}", file=sys.stderr)


if __name__ == "__main__":
    main()
