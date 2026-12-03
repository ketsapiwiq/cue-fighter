#!/usr/bin/env python3
"""Import cue-fighter/CUE-DETR JSON cue files into the local Mixxx database."""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path


DETR_LABELS = {"INTRO", "DROP", "BREAK", "BUILD", "CUT", "OUTRO", "MIX IN", "cue"}
DETR_COLORS = {0xCC0000, 0xCC0044, 0x00CC00, 0x00CCCC, 0xCCCC00, 0x0000CC}


def color_int(value: str | None) -> int:
    if not value:
        return 0x00FF8000
    v = value.strip().lstrip("#")
    try:
        return int(v, 16) & 0x00FFFFFF
    except ValueError:
        return 0x00FF8000


def find_track_ids(conn: sqlite3.Connection, path: str) -> list[int]:
    rows = conn.execute(
        "SELECT l.id FROM library l JOIN track_locations tl ON tl.id = l.location "
        "WHERE tl.location = ?",
        (path,),
    ).fetchall()
    return [r[0] for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cues-dir", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--db", type=Path, default=Path.home() / ".mixxx/mixxxdb.sqlite")
    ap.add_argument("--max-cues", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite tracks that already have hotcues/loops")
    ap.add_argument("--pre-backup", type=Path, default=None,
                    help="DB snapshot before the first import; replace our cues when the track had none then")
    ap.add_argument("--exclude-file", type=Path, default=None,
                    help="newline-delimited absolute audio paths that must never be modified")
    args = ap.parse_args()

    excluded = set()
    if args.exclude_file:
        excluded = {
            line.strip()
            for line in args.exclude_file.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        }

    files = sorted(args.cues_dir.rglob("*.cues.json"))
    print(f"cue files: {len(files)}")

    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA foreign_keys = OFF")
    added = skipped_existing = missing_file = missing_db = excluded_count = 0
    cues_written = 0
    details: list[str] = []

    if not args.dry_run:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = args.db.with_name(args.db.name + f".pre-cue-detr-{stamp}")
        shutil.copy2(args.db, backup)
        print(f"backup: {backup}")
        conn.execute("BEGIN IMMEDIATE")

    try:
        for json_path in files:
            rel = Path(str(json_path)[: -len(".cues.json")])
            try:
                rel_path = rel.relative_to(args.cues_dir)
            except ValueError:
                rel_path = Path(json_path.name[: -len(".cues.json")])
            audio_path = args.root / rel_path
            if str(audio_path) in excluded:
                excluded_count += 1
                details.append(f"excluded: {audio_path}")
                continue
            if not audio_path.exists():
                missing_file += 1
                details.append(f"missing file: {audio_path}")
                continue
            ids = find_track_ids(conn, str(audio_path))
            if not ids:
                missing_db += 1
                details.append(f"not in Mixxx DB: {audio_path}")
                continue

            try:
                doc = json.loads(json_path.read_text())
            except Exception as e:
                details.append(f"bad JSON {json_path}: {e}")
                continue
            cues = doc.get("cues", [])[: args.max_cues]
            cues = [c for c in cues if c.get("ms") is not None]

            for track_id in ids:
                existing = conn.execute(
                    "SELECT count(*) FROM cues WHERE track_id = ? AND "
                    "((type = 1 AND hotcue >= 0) OR type = 4)",
                    (track_id,),
                ).fetchone()[0]
                replace_detr = False
                if existing and not args.force:
                    if args.pre_backup:
                        pre = sqlite3.connect(f"file:{args.pre_backup}?mode=ro", uri=True)
                        try:
                            pre_n = pre.execute(
                                "SELECT count(*) FROM cues WHERE track_id = ? AND "
                                "((type = 1 AND hotcue >= 0) OR type = 4)",
                                (track_id,),
                            ).fetchone()[0]
                        finally:
                            pre.close()
                        # Replace only rows that look exactly like our generated
                        # output. A blank/new user cue added after the snapshot
                        # must not be mistaken for an earlier import.
                        if pre_n == 0:
                            rows = conn.execute(
                                "SELECT type, label, color FROM cues WHERE track_id = ? AND "
                                "((type = 1 AND hotcue >= 0) OR type = 4)",
                                (track_id,),
                            ).fetchall()
                            replace_detr = all(
                                typ == 1 and (label or "") in DETR_LABELS and color in DETR_COLORS
                                for typ, label, color in rows
                            )
                    if not replace_detr:
                        skipped_existing += 1
                        details.append(f"skip existing cues: {audio_path}")
                        continue
                if args.dry_run:
                    added += 1
                    cues_written += len(cues)
                    continue
                samplerate, channels, duration = conn.execute(
                    "SELECT samplerate, channels, duration FROM library WHERE id = ?", (track_id,)
                ).fetchone()
                channels = channels or 2
                if not samplerate:
                    details.append(f"skip unknown samplerate: {audio_path}")
                    continue
                max_samples = int((duration or 0) * samplerate * channels)
                if not max_samples:
                    details.append(f"skip unknown duration: {audio_path}")
                    continue
                track_cues = [c for c in cues
                              if int(c["ms"]) * samplerate * channels / 1000.0 <= max_samples]
                conn.execute(
                    "DELETE FROM cues WHERE track_id = ? AND type = 1 AND hotcue >= 0",
                    (track_id,),
                )
                for c in track_cues:
                    # Mixxx counts interleaved samples: stereo position = 2 * frames.
                    pos_samples = int(round(int(c["ms"]) * samplerate * channels / 1000.0))
                    conn.execute(
                        "INSERT INTO cues (track_id, type, position, length, hotcue, label, color) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            track_id,
                            1,
                            pos_samples,
                            0,
                            int(c.get("index", 0)),
                            c.get("label") or "cue",
                            color_int(c.get("color")),
                        ),
                    )
                added += 1
                cues_written += len(track_cues)

        if not args.dry_run:
            conn.execute("COMMIT")
    except Exception:
        if not args.dry_run:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()

    print(f"tracks written: {added}")
    print(f"cues written: {cues_written}")
    print(f"skipped (already cues): {skipped_existing}")
    print(f"missing audio files: {missing_file}")
    print(f"not in Mixxx DB: {missing_db}")
    print(f"excluded: {excluded_count}")
    if details:
        print("\n".join(details[:40]))
        if len(details) > 40:
            print(f"... {len(details) - 40} more")
    return 0


if __name__ == "__main__":
    sys.exit(main())
