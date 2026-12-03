#!/usr/bin/env python3
"""Run cue-fighter/CUE-DETR over a list of files, writing mirrored JSON outputs."""
from __future__ import annotations
import argparse, json, sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from matplotlib import cm
from transformers import DetrForObjectDetection, DetrImageProcessor

import detect_cues as dc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("listfile", type=Path)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("-c", "--checkpoint", default="disco-eth/cue-detr")
    ap.add_argument("-s", "--sensitivity", type=float, default=0.9)
    ap.add_argument("-r", "--radius", type=int, default=16)
    ap.add_argument("--max-cues", type=int, default=8)
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--snap", choices=["off", "beat", "bar"], default="beat")
    ap.add_argument("--grid", choices=["quantized", "detected"], default="quantized")
    ap.add_argument("--min-gap-beats", type=float, default=4.0)
    ap.add_argument("--downbeats", type=Path, default=None)
    ap.add_argument("--sidecars", type=Path, default=None)
    args = ap.parse_args()

    dev = dc.device()
    print(f"loading {args.checkpoint} on {dev} ...", flush=True)
    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    model = DetrForObjectDetection.from_pretrained(args.checkpoint).to(dev)

    args.outdir.mkdir(parents=True, exist_ok=True)
    failed = []
    tracks = [Path(line.strip()) for line in args.listfile.read_text().splitlines() if line.strip()]
    for n, track in enumerate(tracks, 1):
        rel = track.relative_to(args.root)
        out = args.outdir / (str(rel) + ".cues.json")
        if out.exists() and out.stat().st_size > 0:
            continue
        try:
            y = dc.load_audio(track)
        except Exception as e:
            print(f"skip {track.name}: {e}", file=sys.stderr, flush=True)
            failed.append(str(track))
            continue
        bpm_hint = dc.bpm_from_name(track.name)
        db = None
        if args.sidecars:
            side = args.sidecars / (str(rel) + ".beats.json")
            if side.exists():
                db = json.loads(side.read_text())
        if db is None:
            db = dc.load_downbeats(track, args.downbeats)
        positions, scores = dc.raw_detections(track, model, processor, dev, y=y)
        # tempo first: the picker's gap filter is expressed in beats
        bpm = bpm_hint or (db["bpm"] if db and db.get("bpm") else None) or dc.beat_grid(y)[0]
        # pick the N best-separated candidates directly — picking then truncating is
        # what left cues bunched in the first half of short tracks (see peak_pick)
        times = dc.peak_pick(positions, scores, args.sensitivity, args.radius,
                             max_cues=args.max_cues,
                             min_gap_s=args.min_gap_beats * 60.0 / bpm)
        raw_n = len(times)
        grid_src = args.grid
        if args.snap != "off":
            if db is not None:
                grid = np.asarray(db["downbeats"] if args.snap == "bar" else db["beats"], dtype=float)
                grid_src = "beatthis"
            elif args.grid == "quantized":
                beats = dc.quantized_grid(y, bpm, len(y) / dc.SR)
                grid = dc.bar_starts(y, beats) if args.snap == "bar" else beats
            else:
                beats = dc.beat_grid(y, bpm)[1]
                grid = dc.bar_starts(y, beats) if args.snap == "bar" else beats
            times = dc.snap_times(times, grid)
        times = dc.enforce_min_gap(times, args.min_gap_beats * 60.0 / bpm)
        dropped = raw_n - len(times)
        times = times[: args.max_cues]
        labels = [] if args.no_labels else dc.label_cues(y, times, bpm)
        cues = []
        for i, t in enumerate(times):
            cue = {"index": i, "ms": max(0, int(round(t * 1000)))}
            if labels:
                cue["label"] = labels[i]
                cue["color"] = dc.LABEL_COLORS[labels[i]]
            else:
                cue["label"] = "cue"
            cues.append(cue)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "generated": datetime.now().isoformat(timespec="seconds"),
            "checkpoint": args.checkpoint,
            "sensitivity": args.sensitivity,
            "radius": args.radius,
            "snap": args.snap,
            "grid": grid_src,
            "min_gap_beats": args.min_gap_beats,
            "max_cues": args.max_cues,
            "bpm": round(bpm, 2),
            "dropped_too_close": dropped,
            "labelled": not args.no_labels,
        }
        out.write_text(json.dumps({"meta": meta, "cues": cues}, indent=2))
        summary = ", ".join(f"{n}x{l}" for l, n in Counter(labels).most_common()) if labels else "unlabelled"
        print(f"[{n}/{len(tracks)}] {track.name}: {len(cues)} cues @{bpm:.0f}bpm [{grid_src} {args.snap}-snap, -{dropped} too close] ({summary}) -> {out}", flush=True)
    if failed:
        print(f"\n{len(failed)} of {len(tracks)} track(s) could not be read:", file=sys.stderr)
        for name in failed:
            print(f"  {name}", file=sys.stderr)


if __name__ == "__main__":
    main()
