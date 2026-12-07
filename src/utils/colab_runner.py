"""Automated Google Colab A100 runner built over `google-colab-cli` (`colab`)."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from src.utils.config import find_repo_root, load_env

DEFAULT_EXCLUDE_DIRS = {
    ".venv",
    "venv",
    "env",
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "artifacts",
    "logs",
    "wandb",
}
DEFAULT_EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".tar.gz"}
GDRIVE_SUBDIRS = ("data", "checkpoints", "logs", "rag_index", "eval_results")

_URL_RE = re.compile(r"https://[^\s]+")
_EMAIL_RE = re.compile(r"Email:\s*([^\s]+)")
_BALANCE_RE = re.compile(r"Current balance:\s*([0-9.]+)\s+compute units")
_RATE_RE = re.compile(r"Usage rate:\s*([^\n]+)")


class ColabRunnerError(RuntimeError):
    """Raised when a `colab` CLI invocation fails."""


@dataclass
class ColabStatus:
    """Snapshot of Colab authentication, compute-unit balance, and active sessions."""

    email: str | None = None
    compute_units: float | None = None
    usage_rate: str | None = None
    sessions_raw: str = ""
    active_sessions: list[str] = field(default_factory=list)


@dataclass
class DriveMountResult:
    """Outcome of attempting to mount Google Drive inside a Colab session."""

    mounted: bool
    mount_path: str
    auth_required: bool = False
    auth_url: str | None = None
    gdrive_root: str | None = None
    output: str = ""


@dataclass
class RemoteExecResult:
    """Result of executing Python or shell code on a Colab session."""

    returncode: int
    stdout: str
    stderr: str
    remote_log_path: str | None = None


def resolve_colab_bin(explicit_bin: str | Path | None = None) -> str:
    """Resolve the `colab` CLI binary path with fallback to `~/.local/bin/colab`."""
    candidates: list[Path | str] = []
    if explicit_bin is not None:
        candidates.append(explicit_bin)
    env_bin = os.environ.get("COLAB_CLI_BIN")
    if env_bin:
        candidates.append(env_bin)
    which_bin = shutil.which("colab")
    if which_bin:
        candidates.append(which_bin)
    candidates.append(Path.home() / ".local" / "bin" / "colab")

    for cand in candidates:
        cand_path = Path(cand)
        if cand_path.is_file() and os.access(cand_path, os.X_OK):
            return str(cand_path)

    raise FileNotFoundError(
        "Could not locate `colab` CLI binary. Install `google-colab-cli` or set COLAB_CLI_BIN."
    )


def create_repo_archive(
    local_root: Path,
    archive_path: Path,
    *,
    include_env: bool = True,
    exclude_dirs: set[str] | None = None,
) -> Path:
    """Package the local repository into a `.tar.gz` archive excluding local caches/venvs."""
    root = local_root.resolve()
    excluded = set(DEFAULT_EXCLUDE_DIRS)
    if exclude_dirs:
        excluded.update(exclude_dirs)

    def _filter(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
        rel_parts = Path(tarinfo.name).parts
        if any(part in excluded for part in rel_parts):
            return None
        if not include_env and rel_parts and rel_parts[-1] == ".env":
            return None
        if any(tarinfo.name.endswith(sfx) for sfx in DEFAULT_EXCLUDE_SUFFIXES):
            return None
        return tarinfo

    with tarfile.open(archive_path, "w:gz") as tar:
        for entry in sorted(root.iterdir()):
            if entry.name in excluded:
                continue
            if not include_env and entry.name == ".env":
                continue
            tar.add(entry, arcname=entry.name, filter=_filter)

    return archive_path


def _parse_active_sessions(sessions_output: str) -> list[str]:
    """Extract active session names from `colab sessions` output."""
    if "No active sessions" in sessions_output:
        return []
    names: list[str] = []
    for line in sessions_output.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("[colab]") or stripped.startswith("─"):
            continue
        if stripped.lower().startswith("name") or stripped.startswith("╭") or stripped.startswith("╰"):
            continue
        if "│" in stripped:
            cells = [c.strip() for c in stripped.strip("│").split("│")]
            if cells and cells[0] and cells[0].lower() != "session":
                names.append(cells[0])
        else:
            token = stripped.split()[0]
            if token and not token.startswith("["):
                names.append(token)
    return names


class ColabRunner:
    """Programmatic runner for managing Colab A100 sessions, syncing code, and streaming logs."""

    def __init__(
        self,
        *,
        colab_bin: str | Path | None = None,
        local_root: str | Path | None = None,
        remote_root: str = "/content/math-reasoning-grpo",
        auth_mode: str = "oauth2",
    ) -> None:
        self.colab_bin = resolve_colab_bin(colab_bin)
        self.local_root = Path(local_root).resolve() if local_root else find_repo_root()
        self.remote_root = remote_root
        self.auth_mode = auth_mode

    def _build_cmd(self, *args: str) -> list[str]:
        return [self.colab_bin, "--auth", self.auth_mode, *args]

    def _run_cli(
        self,
        args: Sequence[str],
        *,
        stdin_text: str | None = None,
        timeout: float | None = 120.0,
        check: bool = True,
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        cmd = self._build_cmd(*args)
        run_env = None
        if extra_env:
            run_env = os.environ.copy()
            run_env.update(extra_env)
        proc = subprocess.run(
            cmd,
            input=stdin_text,
            text=True,
            capture_output=True,
            timeout=timeout,
            env=run_env,
        )
        if check and proc.returncode != 0:
            raise ColabRunnerError(
                f"Command {' '.join(cmd)} failed (exit {proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return proc

    def check_connection(self) -> ColabStatus:
        """Verify Colab authentication, compute balance, and active sessions."""
        whoami_proc = self._run_cli(["whoami"], check=False, timeout=30.0)
        usage_proc = self._run_cli(["usage"], check=False, timeout=30.0)
        sessions_proc = self._run_cli(["sessions"], check=False, timeout=30.0)

        if whoami_proc.returncode != 0:
            raise ColabRunnerError(
                f"Colab CLI auth check failed: {whoami_proc.stderr or whoami_proc.stdout}"
            )

        email_match = _EMAIL_RE.search(whoami_proc.stdout)
        balance_match = _BALANCE_RE.search(usage_proc.stdout)
        rate_match = _RATE_RE.search(usage_proc.stdout)

        return ColabStatus(
            email=email_match.group(1) if email_match else None,
            compute_units=float(balance_match.group(1)) if balance_match else None,
            usage_rate=rate_match.group(1).strip() if rate_match else None,
            sessions_raw=sessions_proc.stdout.strip(),
            active_sessions=_parse_active_sessions(sessions_proc.stdout),
        )

    def start_session(
        self,
        session: str = "math-a100",
        *,
        gpu: str | None = "A100",
        high_mem: bool = False,
        assign_retries: int | None = None,
        retry_backoff: float | None = None,
    ) -> str:
        """Allocate a new Colab session (defaulting to A100 GPU)."""
        args = ["new", "-s", session]
        if gpu:
            args.extend(["--gpu", gpu])
        if high_mem:
            args.append("--high-mem")
        extra_env: dict[str, str] = {}
        if assign_retries is not None:
            extra_env["COLAB_CLI_ASSIGN_RETRIES"] = str(assign_retries)
        if retry_backoff is not None:
            extra_env["COLAB_CLI_RETRY_BACKOFF"] = str(retry_backoff)
        proc = self._run_cli(args, timeout=300.0, extra_env=extra_env or None)
        return proc.stdout.strip()

    def ensure_session(
        self,
        session: str = "math-a100",
        *,
        gpu: str | None = "A100",
        high_mem: bool = False,
        assign_retries: int | None = None,
        retry_backoff: float | None = None,
    ) -> bool:
        """Ensure `session` exists; returns True if newly created, False if already active."""
        status = self.check_connection()
        if session in status.active_sessions:
            return False
        self.start_session(
            session=session,
            gpu=gpu,
            high_mem=high_mem,
            assign_retries=assign_retries,
            retry_backoff=retry_backoff,
        )
        return True

    def stop_session(self, session: str) -> str:
        """Stop and release a running Colab VM session."""
        proc = self._run_cli(["stop", "-s", session], timeout=60.0)
        return proc.stdout.strip()

    def upload_file(self, session: str, local_path: str | Path, remote_path: str) -> str:
        """Upload a local file to the remote Colab session."""
        src = Path(local_path)
        if not src.exists():
            raise FileNotFoundError(f"Local file to upload not found: {src}")
        proc = self._run_cli(["upload", "-s", session, str(src), remote_path], timeout=180.0)
        return proc.stdout.strip()

    def download_file(self, session: str, remote_path: str, local_path: str | Path) -> Path:
        """Download a remote file from the Colab session."""
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        self._run_cli(["download", "-s", session, remote_path, str(dst)], timeout=180.0)
        return dst

    def run_python(
        self,
        session: str,
        code: str,
        *,
        timeout: float = 0.0,
        env_vars: dict[str, str] | None = None,
        local_timeout: float | None = None,
    ) -> RemoteExecResult:
        """Execute Python code on the Colab session kernel via `colab exec`."""
        args: list[str] = ["exec", "-s", session, "--timeout", str(timeout)]
        if env_vars:
            for key, val in env_vars.items():
                args.extend(["--env", f"{key}={val}"])

        proc = self._run_cli(
            args,
            stdin_text=code,
            timeout=local_timeout,
            check=False,
        )
        return RemoteExecResult(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    def sync_repo(
        self,
        session: str,
        *,
        include_env: bool = True,
        remote_root: str | None = None,
    ) -> str:
        """Archive local repo, upload to Colab, and extract into `remote_root`."""
        target_root = remote_root or self.remote_root
        remote_tar = "/content/_repo_sync.tar.gz"
        with tempfile.TemporaryDirectory() as tmpdir:
            archive_path = Path(tmpdir) / "repo.tar.gz"
            create_repo_archive(self.local_root, archive_path, include_env=include_env)
            self.upload_file(session, archive_path, remote_tar)

        extract_code = (
            "import os, shutil, tarfile\n"
            f"target = {target_root!r}\n"
            f"tar_path = {remote_tar!r}\n"
            "os.makedirs(target, exist_ok=True)\n"
            "with tarfile.open(tar_path, 'r:gz') as tf:\n"
            "    tf.extractall(target)\n"
            "os.remove(tar_path)\n"
            "print(f'Synced repo to {target} ({len(os.listdir(target))} top-level entries)')\n"
        )
        res = self.run_python(session, extract_code, timeout=120.0, local_timeout=180.0)
        if res.returncode != 0:
            raise ColabRunnerError(
                f"Failed to extract synced repo on {session}:\n{res.stdout}\n{res.stderr}"
            )
        return res.stdout.strip()

    def mount_drive(
        self,
        session: str,
        *,
        mount_path: str = "/content/drive",
        gdrive_root: str | None = None,
        timeout: float = 45.0,
    ) -> DriveMountResult:
        """Attempt non-interactive Google Drive mount; detects OAuth consent prompt without hanging."""
        check_code = (
            "import os\n"
            f"p = {mount_path!r}\n"
            "print('ALREADY_MOUNTED' if os.path.ismount(p) or os.path.isdir(os.path.join(p, 'MyDrive')) else 'NOT_MOUNTED')\n"
        )
        probe = self.run_python(session, check_code, timeout=30.0, local_timeout=45.0)
        if "ALREADY_MOUNTED" in probe.stdout:
            if gdrive_root:
                self._ensure_gdrive_dirs(session, gdrive_root)
            return DriveMountResult(
                mounted=True,
                mount_path=mount_path,
                gdrive_root=gdrive_root,
                output="Google Drive already mounted.",
            )

        cmd = self._build_cmd("drivemount", "-s", session, mount_path)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

        lines: list[str] = []
        auth_required = False
        auth_url: str | None = None

        def _terminate_proc(sig: int = signal.SIGTERM) -> None:
            if proc.poll() is not None:
                return
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.kill() if sig == signal.SIGKILL else proc.terminate()
                except OSError:
                    pass

        def _reader() -> None:
            nonlocal auth_required, auth_url
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.append(line)
                if "REQUIRED: Google Drive Authorization needed" in line:
                    auth_required = True
                if auth_required and auth_url is None:
                    match = _URL_RE.search(line)
                    if match:
                        auth_url = match.group(0)
                if "Press Enter after you have granted access" in line:
                    _terminate_proc(signal.SIGTERM)
                    break

        thread = threading.Thread(target=_reader, daemon=True)
        thread.start()

        deadline = time.monotonic() + timeout
        while thread.is_alive() and time.monotonic() < deadline:
            if auth_required and auth_url is not None:
                time.sleep(0.5)
                _terminate_proc(signal.SIGTERM)
                break
            time.sleep(0.25)

        if proc.poll() is None:
            _terminate_proc(signal.SIGTERM)
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                _terminate_proc(signal.SIGKILL)

        thread.join(timeout=2.0)
        output = "".join(lines).strip()

        if auth_required:
            return DriveMountResult(
                mounted=False,
                mount_path=mount_path,
                auth_required=True,
                auth_url=auth_url,
                gdrive_root=gdrive_root,
                output=output,
            )

        verify = self.run_python(session, check_code, timeout=30.0, local_timeout=45.0)
        mounted = "ALREADY_MOUNTED" in verify.stdout
        if mounted and gdrive_root:
            self._ensure_gdrive_dirs(session, gdrive_root)
        return DriveMountResult(
            mounted=mounted,
            mount_path=mount_path,
            auth_required=False,
            gdrive_root=gdrive_root,
            output=output,
        )

    def _ensure_gdrive_dirs(self, session: str, gdrive_root: str) -> None:
        dirs_json = json.dumps([f"{gdrive_root}/{sub}" for sub in GDRIVE_SUBDIRS])
        code = (
            "import json, os\n"
            f"root = {gdrive_root!r}\n"
            f"subdirs = json.loads({dirs_json!r})\n"
            "os.makedirs(root, exist_ok=True)\n"
            "for d in subdirs:\n"
            "    os.makedirs(d, exist_ok=True)\n"
            "print('GDRIVE_DIRS_OK')\n"
        )
        res = self.run_python(session, code, timeout=30.0, local_timeout=45.0)
        if res.returncode != 0 or "GDRIVE_DIRS_OK" not in res.stdout:
            raise ColabRunnerError(
                f"Failed to create Google Drive directories under {gdrive_root}: {res.stdout} {res.stderr}"
            )

    def install_requirements(
        self,
        session: str,
        *,
        req_path: str | None = None,
        timeout: float = 0.0,
    ) -> RemoteExecResult:
        """Install Colab GPU packages from `requirements-colab.txt` on the VM."""
        target_req = req_path or f"{self.remote_root}/requirements-colab.txt"
        return self.run_remote_command(
            session,
            f"uv pip install --system -r {target_req} || pip install -r {target_req}",
            log_name="install_colab_reqs",
            timeout=timeout,
        )

    def run_remote_command(
        self,
        session: str,
        command: str,
        *,
        workdir: str | None = None,
        log_name: str | None = None,
        gdrive_root: str | None = None,
        timeout: float = 0.0,
    ) -> RemoteExecResult:
        """Run a shell command on the Colab VM, teeing output to `/content/logs/` (and Drive)."""
        target_dir = workdir or self.remote_root
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", log_name or "job")
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        remote_log = f"/content/logs/{slug}_{timestamp}.log"

        py_code = (
            "import os, shutil, subprocess, sys\n"
            f"workdir = {target_dir!r}\n"
            f"cmd = {command!r}\n"
            f"log_path = {remote_log!r}\n"
            f"gdrive_root = {gdrive_root!r}\n"
            "os.makedirs(os.path.dirname(log_path), exist_ok=True)\n"
            "os.makedirs(workdir, exist_ok=True)\n"
            "proc = subprocess.Popen(\n"
            "    ['bash', '-lc', cmd],\n"
            "    cwd=workdir,\n"
            "    stdout=subprocess.PIPE,\n"
            "    stderr=subprocess.STDOUT,\n"
            "    text=True,\n"
            "    bufsize=1,\n"
            ")\n"
            "with open(log_path, 'w', encoding='utf-8') as logf:\n"
            "    assert proc.stdout is not None\n"
            "    for line in proc.stdout:\n"
            "        sys.stdout.write(line)\n"
            "        sys.stdout.flush()\n"
            "        logf.write(line)\n"
            "        logf.flush()\n"
            "rc = proc.wait()\n"
            "if gdrive_root and os.path.isdir('/content/drive/MyDrive'):\n"
            "    drive_logs = os.path.join(gdrive_root, 'logs')\n"
            "    os.makedirs(drive_logs, exist_ok=True)\n"
            "    shutil.copy2(log_path, os.path.join(drive_logs, os.path.basename(log_path)))\n"
            "if rc != 0:\n"
            "    raise SystemExit(rc)\n"
        )
        res = self.run_python(session, py_code, timeout=timeout)
        res.remote_log_path = remote_log
        return res

    def read_remote_log(self, session: str, remote_log_path: str, *, tail_lines: int = 100) -> str:
        """Read the last `tail_lines` lines from a remote log file on the VM."""
        code = (
            "from collections import deque\n"
            f"p = {remote_log_path!r}\n"
            "with open(p, 'r', encoding='utf-8', errors='replace') as f:\n"
            f"    for line in deque(f, maxlen={int(tail_lines)}):\n"
            "        print(line, end='')\n"
        )
        res = self.run_python(session, code, timeout=30.0, local_timeout=45.0)
        if res.returncode != 0:
            raise ColabRunnerError(f"Failed to read remote log {remote_log_path}: {res.stderr}")
        return res.stdout

    def session_log(self, session: str, *, lines: int = 30) -> str:
        """Fetch recent structured session events via `colab log`."""
        proc = self._run_cli(["log", "-s", session, "-n", str(lines)], timeout=30.0)
        return proc.stdout.strip()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.utils.colab_runner",
        description="Manage Google Colab A100 sessions, code sync, Drive mount, and remote runs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="Check Colab CLI auth, balance, and active sessions.")

    p_start = sub.add_parser("start", help="Start a Colab runtime session.")
    p_start.add_argument("-s", "--session", default="math-a100")
    p_start.add_argument("--gpu", default="A100")
    p_start.add_argument("--high-mem", action="store_true")

    p_stop = sub.add_parser("stop", help="Stop a Colab runtime session.")
    p_stop.add_argument("-s", "--session", required=True)

    p_sync = sub.add_parser("sync", help="Sync local repository to remote /content.")
    p_sync.add_argument("-s", "--session", required=True)
    p_sync.add_argument("--no-env", action="store_true")

    p_mount = sub.add_parser("mount-drive", help="Mount Google Drive on the Colab VM.")
    p_mount.add_argument("-s", "--session", required=True)
    p_mount.add_argument("--mount-path", default="/content/drive")
    p_mount.add_argument("--timeout", type=float, default=45.0)

    p_exec = sub.add_parser("exec", help="Execute a shell command inside remote repo.")
    p_exec.add_argument("-s", "--session", required=True)
    p_exec.add_argument("--cmd", required=True)
    p_exec.add_argument("--log-name", default="exec")
    p_exec.add_argument("--timeout", type=float, default=0.0)

    p_logs = sub.add_parser("logs", help="Show colab session logs or tail a remote log file.")
    p_logs.add_argument("-s", "--session", required=True)
    p_logs.add_argument("--file", dest="remote_file", default=None)
    p_logs.add_argument("-n", "--lines", type=int, default=50)

    p_dl = sub.add_parser("download", help="Download an artifact from the Colab VM.")
    p_dl.add_argument("-s", "--session", required=True)
    p_dl.add_argument("--remote", required=True)
    p_dl.add_argument("--local", required=True)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    runner = ColabRunner()

    if args.command == "check":
        status = runner.check_connection()
        print(f"Email: {status.email}")
        print(f"Balance: {status.compute_units} compute units")
        print(f"Usage rate: {status.usage_rate}")
        print(f"Active sessions: {status.active_sessions or 'none'}")
        return 0

    if args.command == "start":
        out = runner.start_session(args.session, gpu=args.gpu, high_mem=args.high_mem)
        if out:
            print(out)
        return 0

    if args.command == "stop":
        out = runner.stop_session(args.session)
        if out:
            print(out)
        return 0

    if args.command == "sync":
        out = runner.sync_repo(args.session, include_env=not args.no_env)
        print(out)
        return 0

    if args.command == "mount-drive":
        env = load_env()
        res = runner.mount_drive(
            args.session,
            mount_path=args.mount_path,
            gdrive_root=env.gdrive_root,
            timeout=args.timeout,
        )
        print(json.dumps({
            "mounted": res.mounted,
            "mount_path": res.mount_path,
            "auth_required": res.auth_required,
            "auth_url": res.auth_url,
            "gdrive_root": res.gdrive_root,
        }, indent=2))
        return 0 if res.mounted else 2

    if args.command == "exec":
        env = load_env()
        res = runner.run_remote_command(
            args.session,
            args.cmd,
            log_name=args.log_name,
            gdrive_root=env.gdrive_root,
            timeout=args.timeout,
        )
        if res.stdout:
            print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, end="", file=sys.stderr)
        return res.returncode

    if args.command == "logs":
        if args.remote_file:
            print(runner.read_remote_log(args.session, args.remote_file, tail_lines=args.lines))
        else:
            print(runner.session_log(args.session, lines=args.lines))
        return 0

    if args.command == "download":
        saved = runner.download_file(args.session, args.remote, args.local)
        print(f"Downloaded to {saved}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
