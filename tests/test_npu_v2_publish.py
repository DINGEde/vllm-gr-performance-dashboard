"""Run with unittest on the host. All Git traffic stays in temporary repositories."""
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from tools.daily_benchmark import npu_v2_publish as pub


def scenario(slug):
    batch, beam, length = map(int, re.findall(r"\d+", slug))
    count = 100 // batch
    hit = length > 128
    status = "verified" if hit else "no_reusable_block"
    cache = dict(status=status, verified=hit, verified_pairs=count if hit else 0,
                 samples=[dict(status=status)] * count,
                 observed_pairs=count, pairs=count, first_cached_tokens=0,
                 repeat_cached_tokens=128 if hit else 0)
    samples = dict(e2e_ms=[2] * count, prefill_ms=[1] * count, decode_ms=[1] * count)
    return dict(
        schema_version="vllm-gr.offline.raw.v2", device="npu", distributions={},
        model="OneRec-1.7B", source=dict(git_sha="a" * 40), batch_size=batch, beam_width=beam,
        input_length=length, generated_steps=3, num_prompts=100, warmup_requests=4,
        failed=0, completed=100, miss=samples, hit=samples, prefix_cache=dict(cache, scope="canonical"),
        engine_config=dict(device_id="6", block_size=128, runtime="native-ascend",
                           npu_execution="graph", reset_before_repeat=False),
        npu_beam_graph=dict(verified=True, scope="canonical"),
        diagnostic=dict(num_prompts=count, miss=samples, hit=samples,
                        prefix_cache=dict(cache, scope="diagnostic")),
    )


class Publication(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.queue = root / "queue"
        self.board = root / "board"
        self.remote = root / "origin.git"
        self.day = date.today().isoformat()
        self.batch = self.queue / self.day
        env = patch.dict(os.environ, GIT_ALLOW_PROTOCOL="file", GIT_CONFIG_NOSYSTEM="1",
                         GIT_CONFIG_GLOBAL=os.devnull, GIT_AUTHOR_NAME="Tester",
                         GIT_AUTHOR_EMAIL="test@example.org", GIT_COMMITTER_NAME="Tester",
                         GIT_COMMITTER_EMAIL="test@example.org", GIT_RETRY_INTERVAL="0",
                         GIT_FETCH_ATTEMPTS="2", GIT_PUSH_ATTEMPTS="2", GIT_SSH_443="0",
                         NPU_PENDING_DIR=str(self.queue))
        env.start()
        self.addCleanup(env.stop)
        (self.board / "scripts").mkdir(parents=True)
        for name in ("build_npu_dashboard.py", "build_npu_v2_dashboard.py"):
            shutil.copy(pub.BOARD / "scripts" / name, self.board / "scripts")
        board = patch.object(pub, "BOARD", self.board)
        board.start()
        self.addCleanup(board.stop)
        pub.git(self.board, "init", "-q", "-b", "main")
        pub.git(self.board, "add", "scripts")
        pub.git(self.board, "commit", "-qm", "initial")
        pub.git(root, "clone", "-q", "--bare", "board", "origin.git")
        pub.git(self.board, "remote", "add", "origin", self.remote.as_posix())
        source = root / self.day / "OneRec-1.7B"
        for slug in pub.SLUGS:
            (source / slug).mkdir(parents=True)
            (source / slug / pub.RAW).write_bytes(json.dumps(scenario(slug)).encode())
        pub.main("save", str(source), "a" * 40, "6")

    def test_offline_then_resume_and_lost_reply(self):
        network = pub.network
        pushes = []

        def interrupted(repo, operation, *args, **kw):
            if operation != "push":
                return network(repo, operation, *args, **kw)
            pushes.append(args)
            if len(pushes) == 3:
                self.assertFalse(network(repo, operation, *args, **kw))
            return "Connection timed out"

        with patch.object(pub, "network", interrupted):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                pub.main("publish")
            self.assertEqual(len(pushes), 2)
            self.assertTrue(self.batch.is_dir())
            self.assertFalse(pub.git(self.board, "status", "--porcelain"))
            self.assertEqual(pub.git(self.board, "rev-parse", "HEAD"), pub.git(self.remote, "rev-parse", "HEAD"))
            pub.main("publish")
            # Simulate a crash after remote verification but before local archival.
            (self.queue / "sent" / self.day).rename(self.batch)
            pub.main("publish")
            pub.main("publish")
        self.assertEqual(len(pushes), 3)
        self.assertTrue((self.queue / "sent" / self.day).is_dir())
        snapshot = json.loads(pub.git(self.remote, "show", "main:" + pub.DOCS[0]))
        self.assertEqual(len(snapshot["runs"]), 30)
        self.assertEqual(pub.git(self.remote, "rev-list", "--count", "main"), "2")

    def test_concurrent_update(self):
        other = self.board.parent / "other"
        pub.git(self.board.parent, "clone", "-q", "origin.git", "other")
        (other / "gpu").touch()
        pub.git(other, "add", "gpu")
        pub.git(other, "commit", "-qm", "GPU update")
        network = pub.network

        def race(repo, operation, *args, **kw):
            if operation == "push" and not getattr(race, "done", False):
                race.done = True
                pub.git(other, "push", "-q", "origin", "main")
            return network(repo, operation, *args, **kw)

        with patch.object(pub, "network", race):
            pub.main("publish")
        self.assertTrue((self.board / "gpu").is_file())
        self.assertEqual(pub.git(self.remote, "rev-list", "--count", "main"), "3")

    def test_conflicting_day_and_corrupt_queue(self):
        existing = self.board / pub.ARCHIVE / self.day / "existing"
        existing.parent.mkdir(parents=True)
        existing.touch()
        pub.git(self.board, "add", "runs")
        pub.git(self.board, "commit", "-qm", "existing")
        pub.git(self.board, "push", "-q", "origin", "main")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            pub.main("publish")
        with patch.object(pub, "network", side_effect=AssertionError):
            pub.main("pending")
            next(self.batch.rglob(pub.RAW)).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                pub.main("publish")
        self.assertTrue(self.batch.is_dir())

    def test_fetch_timeout_and_auth_failure(self):
        timeout = subprocess.TimeoutExpired("git fetch", 120)
        responses = [timeout, "git@github.com:owner/test.git", None, "sha"]
        with patch.dict(os.environ, GIT_SSH_443="1"), patch.object(pub, "git", side_effect=responses) as call:
            self.assertEqual(pub.fetch(self.board), "sha")
            ssh = call.call_args_list[2].kwargs["env"]["GIT_SSH_COMMAND"]
            self.assertIn("StrictHostKeyChecking=yes", ssh)
            self.assertIn("-p 443", ssh)
        with patch.object(pub, "git", side_effect=timeout) as call:
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                pub.fetch(self.board)
            self.assertEqual(call.call_count, 2)
        error = subprocess.CalledProcessError(128, "git", stderr="Permission denied (publickey)")
        with patch.object(pub, "git", side_effect=error) as call:
            with self.assertRaisesRegex(RuntimeError, "Permission denied"):
                pub.fetch(self.board)
            call.assert_called_once()

    def test_local_commit_and_changed_origin_block_publication(self):
        pub.git(self.board, "commit", "--allow-empty", "-qm", "private")
        with self.assertRaisesRegex(ValueError, "unpublished"):
            pub.main("publish")
        pub.git(self.board, "remote", "set-url", "origin", "../different.git")
        with self.assertRaisesRegex(ValueError, "origin changed"):
            pub.main("publish")
        self.assertTrue(self.batch.is_dir())
        self.assertEqual(pub.git(self.remote, "rev-list", "--count", "main"), "1")
