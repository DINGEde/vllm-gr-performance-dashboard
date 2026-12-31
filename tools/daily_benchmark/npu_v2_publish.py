"""Git transport and durable outbox for npu_v2_daily_main.sh (host only)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

BOARD = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BOARD / "scripts"))
ARCHIVE = Path("runs/vllm-gr-npu-v2/910B1")
RAW = "vllm-gr-npu-v2.json"
SLUGS = {f"b{b}-bw{w}-in{n}" for b in (1, 2, 4) for w in (128, 256)
         for n in (128, 512, 1024, 5120, 10240)}
DOCS = ("docs/npu-vllm-gr-v2-data.json", "docs/npu-vllm-gr-v2.md")


def validate(path, card, control="0", diag=100, num=100, verbose=False):
    from build_npu_dashboard import collect_raw_v2_points

    slug = path.parent.name
    raw = json.loads(path.read_text(encoding="utf-8"))
    r, = collect_raw_v2_points([path], None)
    if r["scenario_key"] != slug or r["failed"] != 0:
        sys.exit(f"Invalid scenario or failed requests: {slug}")
    cfg, graph = r["config"], r["graph"]
    batches = int(num) // raw["batch_size"]
    count = min(int(diag), batches)
    expected = "control_zero" if control == "1" else "verified"
    if control != "1" and raw["input_length"] <= (cfg.get("block_size") or 0):
        expected = "no_reusable_block"
    cache = r.get("prefix_cache", {})
    probe = r.get("diagnostic_prefix_cache", {})
    fields = ["prefill_ms", "decode_ms"] if raw["generated_steps"] > 1 else ["prefill_ms"]
    stage = r["diagnostic_batches"] == count and all(
        len(raw["diagnostic"][side].get(field, [])) == count
        and all(math.isfinite(x) and x > 0 for x in raw["diagnostic"][side].get(field, []))
        for field in fields for side in ("miss", "hit"))
    track = cfg["execution"] == "graph" and raw["generated_steps"] > 1
    graph_ok = (graph.get("verified") is True and graph.get("scope") == "canonical"
                if track else graph.get("scope") == "disabled")
    def evidence(report, pairs):
        return (report.get("status") == expected and report.get("observed_pairs") == pairs
                and report.get("pairs") == pairs and report.get("first_cached_tokens") == 0
                and (report.get("verified") is True and report.get("repeat_cached_tokens", 0) > 0
                     if expected == "verified" else report.get("repeat_cached_tokens") == 0))
    ok = (cfg["device_id"] == card
          and cfg["runtime"] == "native-ascend" and r["completed"] == int(num)
          and len(r["miss_samples"]) == len(r["hit_samples"]) == batches
          and stage and graph_ok and evidence(cache, batches) and (not count or evidence(probe, count)))
    if verbose or not ok:
        print("PASS" if ok else "FAIL", slug, "Stage", count if stage else r.get("diagnostic_unavailable"),
              "Decode", graph.get("workers", graph), "Cache", cache.get("status"), probe.get("status"),
              "KV block", cfg.get("block_size"))
    if not ok:
        print("Cache evidence:", cache, probe)
        sys.exit(f"Unverified scenario: {slug}")
    return raw


def finish_scenario(name, installed, sha, subject, branch, revision, change_file,
                    control, diag, num, card):
    path = Path(name)
    raw = validate(path, card, control, diag, num, verbose=True)
    change = json.loads(Path(change_file).read_text(encoding="utf-8")) if change_file else None
    raw["source"] = dict(repository="vllm-gr", branch=branch, git_sha=sha, git_subject=subject,
                         revision_source=f"{revision} (git archive)", installed_gr_sha=installed,
                         change_since_previous=change)
    path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    path.replace(path.with_name(RAW))


def setting(name, default, minimum=1):
    value = int(os.environ.get(name, default))
    if not minimum <= value <= 86400:
        raise ValueError(f"Invalid {name}: {value}")
    return value


def git(repo, *args, **options):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, text=True,
                          stdout=subprocess.PIPE, **options).stdout.strip()


TRANSIENT = re.compile(
    r"timed? out|timeout|connection (reset|refused|closed|aborted)|could not (resolve|connect)|"
    r"failed to connect|network is unreachable|temporary failure|remote end hung up|"
    r"early eof|unexpected disconnect|gnutls recv error|empty reply|broken pipe|"
    r"SSL_ERROR_SYSCALL|HTTP/2 stream .*not closed cleanly|connection to .* closed|"
    r"HTTP (?:408|429|5\d\d)|returned error: (?:408|429|5\d\d)", re.I)
RACE = re.compile(r"\[rejected\].*\((?:fetch first|non-fast-forward)\)|"
                  r"cannot lock ref 'refs/heads/main': is at .* but expected")


def network(repo, *args, via443=False):
    env = dict(os.environ, LC_ALL="C", GIT_TERMINAL_PROMPT="0")
    if via443:
        env["GIT_SSH_COMMAND"] = "ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o HostName=ssh.github.com -p 443"
    try:
        git(repo, *args, env=env, stderr=subprocess.PIPE, timeout=setting("GIT_NETWORK_TIMEOUT", 120))
        return ""
    except subprocess.TimeoutExpired:
        return f"git {args[0]} timed out"
    except subprocess.CalledProcessError as error:
        msg = error.stderr.strip() or f"git {args[0]} failed ({error.returncode})"
        if not TRANSIENT.search(msg) and not (args[0] == "push" and RACE.search(msg)):
            raise RuntimeError(msg) from error
        return msg


def retry(repo, operation, attempts, action):
    via443 = False
    for attempt in range(1, attempts + 1):
        print(f"Git {operation} {attempt}/{attempts}" + (" (SSH 443)" if via443 else ""), flush=True)
        error = action(via443)
        if not error:
            return
        if attempt == attempts:
            raise RuntimeError(error)
        if (os.getenv("GIT_SSH_443") == "1" and re.search(r"timed? out|timeout", error, re.I)
                and git(repo, "remote", "get-url", "origin").startswith("git@github.com:")):
            via443 = True
        delay = setting("GIT_RETRY_INTERVAL", 60, 0)
        print(f"WARN: {error}\nRetrying {operation} in {delay}s", flush=True)
        time.sleep(delay)


def fetch(repo):
    retry(repo, "fetch", setting("GIT_FETCH_ATTEMPTS", 5), lambda alt: network(
        repo, "fetch", "--no-tags", "--no-recurse-submodules", "origin",
        "refs/heads/main:refs/remotes/origin/main", via443=alt))
    return git(repo, "rev-parse", "--verify", "refs/remotes/origin/main^{commit}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_batch(folder):
    record = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    sha, model = record["git_sha"], record["model"]
    if (folder.is_symlink() or record["date"] != date.fromisoformat(folder.name).isoformat()
            or record["format"] != "npu-daily-v1"
            or not re.fullmatch(r"[0-9a-f]{40}", sha)
            or not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", model)
            or set(record["sha256"]) != SLUGS):
        raise ValueError(f"Invalid batch: {folder}")
    for slug, checksum in record["sha256"].items():
        path = folder / "runs" / slug / RAW
        if digest(path) != checksum:
            raise ValueError(f"Checksum mismatch: {path}")
        raw = validate(path, record["card"])
        cfg = raw["engine_config"]
        if (raw["source"]["git_sha"] != sha or Path(raw["model"]).name != model
                or raw["generated_steps"] != 3 or raw["num_prompts"] != 100
                or raw["warmup_requests"] != 4 or cfg["npu_execution"] != "graph"
                or cfg["reset_before_repeat"] is not False):
            raise ValueError(f"Not a standard daily result: {path}")
    return record


def save(queue, source, sha, card):
    day = date.fromisoformat(source.parent.name).isoformat()
    queue.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=queue) as tmp:
        batch = Path(tmp) / day
        checksums = {}
        for slug in sorted(SLUGS):
            dest = batch / "runs" / slug / RAW
            dest.parent.mkdir(parents=True)
            shutil.copyfile(source / slug / RAW, dest)
            checksums[slug] = digest(dest)
        origin = git(BOARD, "remote", "get-url", "origin")
        record = dict(format="npu-daily-v1", date=day, git_sha=sha, model=source.name,
                      card=card, sha256=checksums, origin_hash=hashlib.sha256(origin.encode()).hexdigest())
        (batch / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        read_batch(batch)
        batch.rename(queue / day)
    print(f"Saved verified 30/30: {queue / day}", flush=True)


def commit_batch(folder, archive, record, base):
    # Rebuild on the latest remote tree. Never rebase or push the user's branch.
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "dashboard"
        git(BOARD, "worktree", "add", "-q", "--detach", str(tree), base)
        try:
            for slug, checksum in record["sha256"].items():
                dest = tree / archive / slug / RAW
                dest.parent.mkdir(parents=True)
                shutil.copyfile(folder / "runs" / slug / RAW, dest)
                if digest(dest) != checksum:
                    raise ValueError(f"Changed while publishing: {slug}")
            subprocess.run([sys.executable, "scripts/build_npu_v2_dashboard.py",
                            "--source", str(ARCHIVE), "--output", "docs"], cwd=tree, check=True)
            git(tree, "add", "--", str(archive), *DOCS)
            git(tree, "commit", "-qm", f"Add native Ascend NPU V2 benchmark {folder.name} "
                f"(GR {record['git_sha'][:8]})", "--", str(archive), *DOCS)
            return git(tree, "rev-parse", "HEAD")
        finally:
            git(BOARD, "worktree", "remove", "--force", str(tree))


def publish(folder, record):
    archive = ARCHIVE / folder.name / record["model"]
    paths = [Path(slug) / RAW for slug in sorted(SLUGS)]
    blobs = git(BOARD, "hash-object", "--no-filters",
                *(str(folder / "runs" / p) for p in paths)).splitlines()
    expected = {(archive / p).as_posix(): blob for p, blob in zip(paths, blobs)}

    def confirmed(tip):
        listing = git(BOARD, "ls-tree", "-r", tip, "--", archive.parent.as_posix())
        if not listing:
            return False
        actual = {name: oid for _, _, oid, name in (line.split(None, 3) for line in listing.splitlines())}
        if actual != expected:
            raise ValueError(f"Conflicting remote results for {folder.name}; retained {folder}")
        return True

    tip = fetch(BOARD)
    if git(BOARD, "merge-base", "HEAD", tip) != git(BOARD, "rev-parse", "HEAD"):
        raise ValueError("dashboard main has unpublished commits")
    base = commit = None

    def attempt(alt):
        nonlocal base, commit, tip
        if tip != base:
            commit = commit_batch(folder, archive, record, tip)
            if not confirmed(commit):
                raise ValueError("No results in prepared commit")
            base = tip
        error = network(BOARD, "push", "--no-follow-tags", "origin",
                        f"{commit}:refs/heads/main", via443=alt)
        # A dropped connection can hide a successful update, even on the last try.
        tip = fetch(BOARD)
        if confirmed(tip):
            return
        return error or "Remote main does not contain the uploaded matrix"

    if not confirmed(tip):
        retry(BOARD, "push", setting("GIT_PUSH_ATTEMPTS", 10), attempt)
    print(f"Verified on origin/main: {folder.name} GR {record['git_sha']} (30/30)", flush=True)
    sent = folder.parent / "sent"
    sent.mkdir(exist_ok=True)
    folder.rename(sent / folder.name)


def main(action, *args):
    if action == "validate":
        return finish_scenario(*args)
    if action == "fetch":
        fetch(Path(args[0]))
        return
    queue = Path(os.environ["NPU_PENDING_DIR"]).resolve()
    if action == "save":
        return save(queue, Path(args[0]), *args[1:])
    if action not in ("pending", "publish"):
        raise ValueError("Unknown action")
    batches = sorted(queue.glob("????-??-??"))
    if not batches:
        print(f"No pending results in {queue}")
        return
    if action == "publish":
        if (git(BOARD, "branch", "--show-current") != "main"
                or git(BOARD, "status", "--porcelain", "--untracked-files=no")):
            raise ValueError("publish requires a clean main")
        origin = git(BOARD, "remote", "get-url", "origin")
        if git(BOARD, "remote", "get-url", "--push", "--all", "origin") != origin:
            raise ValueError("Expected one matching fetch and push URL")
    for folder in batches:
        print(f"Pending: {folder}", flush=True)
        record = read_batch(folder)
        print(f"GR {record['git_sha']} verified 30/30", flush=True)
        if action == "publish":
            if record["origin_hash"] != hashlib.sha256(origin.encode()).hexdigest():
                raise ValueError("Dashboard origin changed since the batch was saved")
            publish(folder, record)
    if action == "publish":
        git(BOARD, "merge", "--ff-only", "origin/main")


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"ERROR: {exc}")
