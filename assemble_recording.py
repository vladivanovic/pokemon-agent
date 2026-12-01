#!/usr/bin/env python3
"""assemble_recording.py - build the one video from a --record dir.

    python3 assemble_recording.py RECORD_DIR OUT.mp4 [--chapters FILE]

play_full_game.py --record DIR films every phase attempt and
keeps only the winning attempt's segment (docs S49); this script
concatenates the 34 winning segments, in storyline order, into a
single MP4 and writes a YouTube chapters file (one timestamp per
phase, computed from the kept-frame counts in frames.jsonl).

The assembly is strict, on purpose: every phase must have
exactly one won record WITH a segment. A phase whose winning
attempt's footage was lost (won=true, segment=null - an encoder
failure during the run) or that was never filmed at all fails
the assembly with the phase named, because a "full run" video
with a silent hole in it is worse than no video. Failed attempts
never appear here - they are counted in frames.jsonl and belong
in the video's description notes, not in the film.

Concatenation is a stream copy when the result verifies (same
codec/size/fps across segments by construction); if the copied
file's duration disagrees with the frame log, it falls back to
one re-encode and verifies again.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def load_records(record_dir: Path) -> list:
    log = record_dir / "frames.jsonl"
    if not log.exists():
        raise SystemExit(f"no frames.jsonl in {record_dir}")
    return [json.loads(line) for line in
            log.read_text(encoding="utf-8").splitlines() if line.strip()]


def pick_winners(records: list, phases: list, seg_dir: Path) -> list:
    """[(phase, record)] in storyline order, or SystemExit with
    every problem named."""
    problems = []
    picked = []
    for i, ph in enumerate(phases):
        won = [r for r in records
               if r["phase_index"] == i and r["won"]]
        filmed = [r for r in won if r["segment"]]
        if not won:
            problems.append(f"phase {i + 1} {ph.name}: never won "
                            f"(no winning attempt in frames.jsonl)")
        elif not filmed:
            problems.append(f"phase {i + 1} {ph.name}: winning "
                            f"attempt's segment was lost "
                            f"(see its frames.jsonl note)")
        else:
            if len(filmed) > 1:
                print(f"warning: phase {i + 1} {ph.name} has "
                      f"{len(filmed)} filmed wins; taking the last",
                      file=sys.stderr)
            rec = filmed[-1]
            seg = seg_dir / rec["segment"]
            if not seg.exists():
                problems.append(f"phase {i + 1} {ph.name}: segment "
                                f"{rec['segment']} missing on disk")
            picked.append((ph, rec))
    if problems:
        raise SystemExit("cannot assemble:\n  " + "\n  ".join(problems))
    return picked


def fmt_ts(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,avg_frame_rate,duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout)["streams"][0]


def verify(path: Path, expected_s: float, meta: dict) -> str:
    """'' when the file matches the frame log, else the problem."""
    try:
        st = probe(path)
    except Exception as exc:
        return f"ffprobe failed: {exc!r}"
    if [st["width"], st["height"]] != meta["frame_size"]:
        return (f"frame size {st['width']}x{st['height']} != "
                f"recorded {meta['frame_size']}")
    dur = float(st["duration"])
    tol = max(2.0, expected_s * 0.005)
    if abs(dur - expected_s) > tol:
        return (f"duration {dur:.1f}s vs frame log {expected_s:.1f}s "
                f"(tolerance {tol:.1f}s)")
    return ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Assemble a --record dir's winning phase "
                    "segments into one MP4 + chapters file.")
    ap.add_argument("record_dir")
    ap.add_argument("out")
    ap.add_argument("--chapters",
                    help="chapters file (default: OUT.chapters.txt)")
    args = ap.parse_args(argv)

    record_dir = Path(args.record_dir)
    out = Path(args.out)
    chapters_path = Path(args.chapters) if args.chapters else \
        out.with_suffix(".chapters.txt")
    meta = json.loads((record_dir / "recording.json")
                      .read_text(encoding="utf-8"))
    fps = meta["fps"]

    from play_full_game import build_phases
    phases = build_phases()
    records = load_records(record_dir)
    picked = pick_winners(records, phases, record_dir / "segments")

    total_kept = sum(r["kept_frames"] for _, r in picked)
    expected_s = total_kept / fps

    list_path = record_dir / "concat-list.txt"
    with open(list_path, "w", encoding="utf-8") as fh:
        for _, rec in picked:
            seg = (record_dir / "segments" / rec["segment"]).resolve()
            fh.write(f"file '{seg}'\n")

    def ffmpeg(extra: list) -> None:
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat",
               "-safe", "0", "-i", str(list_path)] + extra + [str(out)]
        subprocess.run(cmd, check=True)

    ffmpeg(["-c", "copy"])
    problem = verify(out, expected_s, meta)
    mode = "stream copy"
    if problem:
        print(f"stream copy failed verification ({problem}); "
              f"re-encoding", file=sys.stderr)
        ffmpeg(["-c:v", "libx264", "-preset", "veryfast",
                "-crf", str(meta["crf"]), "-pix_fmt", "yuv420p",
                "-movflags", "+faststart"])
        problem = verify(out, expected_s, meta)
        mode = "re-encoded"
        if problem:
            raise SystemExit(f"assembly failed verification: {problem}")

    lines = []
    t = 0.0
    for i, (ph, rec) in enumerate(picked):
        lines.append(f"{fmt_ts(t)} {i + 1:02d} {ph.name} - {ph.title}")
        t += rec["kept_frames"] / fps
    chapters_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    failed = [r for r in records if not r["won"]]
    print(f"assembled {out} ({mode}): {len(picked)} phases, "
          f"{total_kept} kept frames, {fmt_ts(expected_s)} "
          f"at {fps} fps")
    print(f"chapters: {chapters_path}")
    print(f"failed attempts excluded from the film: {len(failed)} "
          f"(counted in {record_dir}/frames.jsonl)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
