#!/usr/bin/env python3
"""Report where detected cues land relative to the beat grid.

For every cue within `--tolerance` of a detected beat, counts its phase mod `meter`
and how many sit on a detected bar start. A healthy real-track cue set spreads over
phases but peaks on bar starts; a set dominated by phase 0 means cues are pinned to a
few downbeats (the symptom of bar-snapping a library whose cues sit on other beats).
Diagnostic only — imports librosa, no ML model.

    uv run phase_check.py --cues-dir cues/ --root ~/Music/Mix
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import librosa
import detect_cues as dc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cues-dir", type=Path, required=True, help="dir of *.cues.json")
    ap.add_argument("--root", type=Path, required=True, help="audio root the JSON paths are relative to")
    ap.add_argument("--tolerance", type=float, default=0.12, help="seconds to count a cue as beat-aligned")
    ap.add_argument("--meter", type=int, default=4, help="beats per bar (default 4)")
    args = ap.parse_args()

    hist = {p: 0 for p in range(args.meter)}
    tracks = cues_n = on_bar = 0
    for j in sorted(args.cues_dir.rglob("*.cues.json")):
        rel = Path(str(j)[: -len(".cues.json")]).relative_to(args.cues_dir)
        audio = args.root / rel
        if not audio.exists():
            continue
        try:
            y = dc.load_audio(audio)
        except Exception:
            continue
        bpm = dc.bpm_from_name(audio.name) or dc.beat_grid(y)[0]
        beats = dc.beat_grid(y, bpm)[1]
        if len(beats) < 2 * args.meter:
            continue
        bars = dc.bar_starts(y, beats, args.meter)
        if len(bars) == 0:
            continue
        for c in json.loads(j.read_text()).get("cues", []):
            t = c["ms"] / 1000.0
            idx = int(np.argmin(np.abs(beats - t)))
            if abs(beats[idx] - t) > args.tolerance:
                continue
            hist[idx % args.meter] += 1
            cues_n += 1
            if abs(t - bars[int(np.argmin(np.abs(bars - t)))]) < args.tolerance:
                on_bar += 1
        tracks += 1
    print(f"tracks {tracks}  beat-aligned cues {cues_n}  on detected bar start {on_bar}")
    print(f"phase mod {args.meter} histogram {hist}")


if __name__ == "__main__":
    main()
