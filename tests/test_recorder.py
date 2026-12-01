"""Tests for the phase video recorder (play_full_game.PhaseRecorder,
docs S49) and its Runner wiring. No real ffmpeg and no emulator:
the recorder's encoder seam takes a fake process, and the frame
source is a stub pb with a frame counter and a PIL screen."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

import play_full_game as fg

FRAME_BYTES = fg.PhaseRecorder.WIDTH * fg.PhaseRecorder.HEIGHT * 3


class FakeProc:
    """Stands in for the ffmpeg pipe: swallows stdin, and (like
    ffmpeg) creates the output file it was spawned for."""

    def __init__(self, path, fail_write=False):
        Path(path).write_bytes(b"")
        self.stdin = io.BytesIO()
        if fail_write:
            def boom(_data):
                raise BrokenPipeError("encoder gone")
            self.stdin.write = boom
        self.returncode = 0

    def wait(self, timeout=None):
        return 0


class FakePb:
    def __init__(self):
        self.frame_count = 0
        self.screen = SimpleNamespace(
            image=Image.new("RGB", (160, 144), (12, 34, 56)))


class RecCtx:
    """The slice of Ctx the recorder touches."""

    def __init__(self):
        self.emu = SimpleNamespace(pb=FakePb())
        self.notes = []

    def note(self, msg):
        self.notes.append(msg)


def make_recorder(tmp, every=64, fail_write=False):
    return fg.PhaseRecorder(
        tmp, every=every,
        encoder=lambda p: FakeProc(p, fail_write=fail_write))


def read_log(tmp):
    path = Path(tmp) / "frames.jsonl"
    if not path.exists():
        return []
    return [json.loads(l) for l in
            path.read_text(encoding="utf-8").splitlines() if l.strip()]


class RecorderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ctx = RecCtx()

    def drive(self, rec, frame_counts):
        for fc in frame_counts:
            self.ctx.emu.pb.frame_count = fc
            rec.capture(self.ctx)

    def test_subsampling_keeps_one_in_every(self):
        rec = make_recorder(self.tmp.name, every=64)
        rec.begin(self.ctx, 2, "boulder", 0)
        self.drive(rec, [0, 32, 63, 64, 100, 128, 500])
        rec.end(self.ctx, True)
        (record,) = read_log(self.tmp.name)
        # kept at fc 0 (first), 64, 128, 500 (due 192 passed)
        self.assertEqual(record["kept_frames"], 4)
        self.assertEqual(record["emu_frames"], 500)
        self.assertTrue(record["won"])
        seg = Path(self.tmp.name) / "segments" / record["segment"]
        self.assertTrue(seg.exists())
        self.assertNotIn(".part", seg.name)

    def test_failed_attempt_deletes_segment_but_logs(self):
        rec = make_recorder(self.tmp.name)
        rec.begin(self.ctx, 0, "intro", 0)
        self.drive(rec, [0, 64])
        rec.end(self.ctx, False)
        (record,) = read_log(self.tmp.name)
        self.assertFalse(record["won"])
        self.assertIsNone(record["segment"])
        self.assertEqual(record["kept_frames"], 2)
        segs = list((Path(self.tmp.name) / "segments").glob("*.mp4"))
        self.assertEqual(segs, [])

    def test_won_attempt_with_dead_encoder_loses_segment_loudly(self):
        rec = make_recorder(self.tmp.name, fail_write=True)
        rec.begin(self.ctx, 0, "intro", 0)
        self.drive(rec, [0])
        rec.end(self.ctx, True)
        (record,) = read_log(self.tmp.name)
        # the verdict stands; the footage loss is on the record
        self.assertTrue(record["won"])
        self.assertIsNone(record["segment"])
        self.assertIn("segment lost", record["note"])

    def test_abort_closes_as_failed(self):
        rec = make_recorder(self.tmp.name)
        rec.begin(self.ctx, 5, "rock-tunnel", 1)
        self.drive(rec, [0])
        rec.abort(self.ctx)
        (record,) = read_log(self.tmp.name)
        self.assertFalse(record["won"])
        self.assertIn("aborted", record["note"])

    def test_sequence_continues_across_processes(self):
        log = Path(self.tmp.name) / "frames.jsonl"
        log.write_text('{"seq": 0}\n{"seq": 1}\n', encoding="utf-8")
        rec = make_recorder(self.tmp.name)
        rec.begin(self.ctx, 0, "intro", 0)
        parts = list((Path(self.tmp.name) / "segments")
                     .glob("seg-*.part.mp4"))
        self.assertEqual(len(parts), 1)
        self.assertTrue(parts[0].name.startswith("seg-002-"))
        rec.end(self.ctx, True)
        records = read_log(self.tmp.name)
        self.assertEqual(records[-1]["seq"], 2)

    def test_capture_without_begin_is_a_noop(self):
        rec = make_recorder(self.tmp.name)
        self.drive(rec, [0, 64, 128])
        self.assertEqual(read_log(self.tmp.name), [])


class SpyRecorder:
    def __init__(self):
        self.calls = []

    def begin(self, ctx, index, name, attempt):
        self.calls.append(("begin", index, attempt))

    def end(self, ctx, won):
        self.calls.append(("end", won))

    def abort(self, ctx):
        self.calls.append(("abort",))


class RunCtx:
    """Runner-duck ctx (mirrors test_play_full_game.FakeCtx)."""

    def __init__(self):
        self.notes = []
        self.loads = []
        self.saves = []

    def note(self, msg):
        self.notes.append(msg)

    def state(self):
        return SimpleNamespace(map_id=0, x=3, y=4, in_battle=False,
                               in_dialog=False, money=1, badges=set(),
                               party=[])

    def save_state(self, path):
        Path(path).write_bytes(b"state")
        self.saves.append(str(path))

    def load_state(self, path):
        self.loads.append(str(path))

    def reboot(self):
        pass


class RunnerRecorderWiringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ctx = RunCtx()
        self.spy = SpyRecorder()

    def test_begin_end_pair_per_attempt(self):
        calls = {"n": 0}

        def flaky(ctx):
            calls["n"] += 1
            return calls["n"] >= 2

        phases = [fg.Phase("one", "one", flaky)]
        r = fg.Runner(self.ctx, phases, self.tmp.name,
                      max_retries=2, recorder=self.spy)
        self.assertTrue(r.run())
        self.assertEqual(self.spy.calls,
                         [("begin", 0, 0), ("end", False),
                          ("begin", 0, 1), ("end", True)])

    def test_directive_stop_aborts_segment(self):
        def stopper(ctx):
            raise fg.DirectiveStop("stop")

        phases = [fg.Phase("one", "one", stopper)]
        r = fg.Runner(self.ctx, phases, self.tmp.name,
                      recorder=self.spy)
        self.assertFalse(r.run())
        self.assertEqual(self.spy.calls, [("begin", 0, 0), ("abort",)])
        self.assertTrue(r.stopped_by_directive)

    def test_no_recorder_no_calls_no_problem(self):
        phases = [fg.Phase("one", "one", lambda c: True)]
        r = fg.Runner(self.ctx, phases, self.tmp.name)
        self.assertTrue(r.run())


class FrameHookTests(unittest.TestCase):
    def test_frame_hook_feeds_recorder_after_directives(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = fg.Ctx("unused.gbc", tmp.name)
        seen = []
        ctx.recorder = SimpleNamespace(capture=lambda c: seen.append(c))
        ctx._frame_hook()   # channel None: directive half no-ops
        self.assertEqual(seen, [ctx])


if __name__ == "__main__":
    unittest.main()
