#!/usr/bin/env python3
"""Measure the best per-track cue shift, in beats, by RMS energy step.

For each track, slides every cue by `-N..N` beats and keeps the shift whose median
log energy step (two-bar window after vs before the cue) is largest. A library whose
cues are systematically early/late shows up as a non-zero peak in the "mean" column;
a healthy set peaks at 0. Used to validate a snapping change before trusting it —
it answers "are the cues musically placed?", independent of the detector's score.

    uv run analyze_shift.py --cues-dir cues/ --root ~/Music/Mix --limit 60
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
    ap.add_argument("--cues-dir", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=60, help="analyze at most N tracks (0 = all)")
    ap.add_argument("--shifts", type=int, default=8, help="sweep -N..N beats")
    args = ap.parse_args()

    shifts = range(-args.shifts, args.shifts + 1)
    files = sorted(args.cues_dir.rglob("*.cues.json"))
    if args.limit:
        files = files[: args.limit]
    agg: dict[int, list[float]] = {s: [] for s in shifts}
    per: list[tuple[str, int, int, float]] = []

    for j in files:
        rel = Path(str(j)[: -len(".cues.json")]).relative_to(args.cues_dir)
        audio = args.root / rel
        if not audio.exists():
            continue
        try:
            y = dc.load_audio(audio)
        except Exception:
            continue
        bpm = dc.bpm_from_name(audio.name) or dc.beat_grid(y)[0]
        period = 60.0 / bpm
        rms = librosa.feature.rms(y=y, hop_length=512)[0]
        t = librosa.frames_to_time(np.arange(len(rms)), sr=dc.SR, hop_length=512)
        dur = len(y) / dc.SR
        # non-edge cues only: a window that runs off either end would fake a step
        times = [c["ms"] / 1000 for c in json.loads(j.read_text()).get("cues", [])
                 if 2 * period < c["ms"] / 1000 < dur - 2 * period]
        if not times:
            continue
        best: tuple[int | None, float] = (None, -1e9)
        for s in shifts:
            scores = []
            for tt in times:
                tt += s * period
                if not 2 * period < tt < dur - 2 * period:
                    continue
                before = rms[(t >= tt - 2 * period) & (t < tt)]
                after = rms[(t >= tt) & (t < tt + 2 * period)]
                if before.size == 0 or after.size == 0:
                    continue
                scores.append(np.log((after.mean() + 1e-9) / (before.mean() + 1e-9)))
            if not scores:
                continue
            med = float(np.median(scores))
            agg[s].append(med)
            if med > best[1]:
                best = (s, med)
        if best[0] is not None:
            per.append((audio.name, len(times), best[0], round(best[1], 2)))

    print("shift beats | mean median log energy jump | n tracks")
    for s in shifts:
        if agg[s]:
            print(f"{s:+3d} | {np.mean(agg[s]):+.3f} | {len(agg[s])}")
    print("--- individual best shifts")
    for name, n, s, sc in per:
        print(f"{s:+3d} {sc:+.2f} n={n} {name}")


if __name__ == "__main__":
    main()
