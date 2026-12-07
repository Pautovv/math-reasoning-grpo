"""Automated Yandex DataSphere Jobs (`g1.1` 1x V100 32GB / `g1.2` 2x V100 64GB) runner."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.utils.config import EnvSettings, find_repo_root, load_env

DEFAULT_DOCKER_IMAGE = "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
DEFAULT_INSTANCE_TYPES = ("g1.1",)
DEFAULT_SECRET_VARS = (
    "HF_TOKEN",
    "WANDB_API_KEY",
    "GEMINI_API_KEY",
    "GEMINI_BASE_URL",
    "GEMINI_MODEL",
    "GEMINI_FALLBACK_MODEL",
)
BUNDLE_EXCLUDE_DIRS = {
    ".venv",
    "venv",
    "env",
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "logs",
    "wandb",
    "job_outputs",
}
BUNDLE_EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".tar.gz"}

_JOB_ID_RE = re.compile(r"created job [`']([A-Za-z0-9_-]+)[`']")


class DataSphereRunnerError(RuntimeError):
    """Raised when a `datasphere` CLI command or job execution fails."""


@dataclass
class DataSphereAuthStatus:
    """Authentication and project connectivity status for Yandex DataSphere."""

    authenticated: bool
    project_id: str | None
    auth_method: str | None = None
    raw_output: str = ""
    error: str | None = None


@dataclass
class JobExecutionResult:
    """Result of running a DataSphere Job on `g2.1`."""

    returncode: int
    job_id: str | None
    config_path: str
    log_path: str
    stdout: str
    duration_seconds: float
    outputs: list[str] = field(default_factory=list)


def resolve_datasphere_bin(explicit_bin: str | Path | None = None) -> str:
    """Locate the `datasphere` CLI binary (`.venv/bin/datasphere` or PATH)."""
    candidates: list[Path | str] = []
    if explicit_bin is not None:
        candidates.append(explicit_bin)
    env_bin = os.environ.get("DATASPHERE_CLI_BIN")
    if env_bin:
        candidates.append(env_bin)
    repo_venv = find_repo_root() / ".venv" / "bin" / "datasphere"
    candidates.append(repo_venv)
    which_bin = shutil.which("datasphere")
    if which_bin:
        candidates.append(which_bin)

    for cand in candidates:
        p = Path(cand)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)

    raise FileNotFoundError(
        "Could not locate `datasphere` CLI binary. Install `datasphere` into `.venv`."
    )


def build_repo_bundle(
    local_root: Path,
    bundle_path: Path,
    *,
    include_artifacts: Sequence[str] = (),
    include_env: bool = False,
) -> Path:
    """Create a `.tar.gz` bundle of `src/`, `configs/`, `requirements-colab.txt`, and selected artifacts."""
    root = local_root.resolve()
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    def _filter(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
        rel_parts = Path(tarinfo.name).parts
        if any(part in BUNDLE_EXCLUDE_DIRS for part in rel_parts):
            return None
        if not include_env and rel_parts and rel_parts[-1] == ".env":
            return None
        if any(tarinfo.name.endswith(sfx) for sfx in BUNDLE_EXCLUDE_SUFFIXES):
            return None
        return tarinfo

    include_entries = ["src", "configs", "requirements-colab.txt", "pyproject.toml"]
    if include_env and (root / ".env").exists():
        include_entries.append(".env")

    with tarfile.open(bundle_path, "w:gz") as tar:
        for rel in include_entries:
            p = root / rel
            if p.exists():
                tar.add(p, arcname=rel, filter=_filter)
        for art in include_artifacts:
            art_path = root / art
            if art_path.exists():
                tar.add(art_path, arcname=art, filter=_filter)

    return bundle_path


def build_job_config_dict(
    *,
    name: str,
    desc: str,
    cmd: str,
    inputs: Sequence[tuple[str, str]] = (),
    outputs: Sequence[tuple[str, str]] = (),
    env_vars: Sequence[str] | None = None,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    cloud_instance_types: Sequence[str] = DEFAULT_INSTANCE_TYPES,
    storage_size: str | None = None,
    attach_project_disk: bool = True,
    graceful_shutdown_timeout: str = "30s",
) -> dict[str, Any]:
    """Build a valid Yandex DataSphere Job YAML dict (`datasphere==0.10.0` schema)."""
    cfg: dict[str, Any] = {
        "name": name,
        "desc": desc,
        "cmd": cmd.strip(),
        "cloud-instance-types": list(cloud_instance_types),
        "graceful-shutdown": {
            "signal": "SIGTERM",
            "timeout": graceful_shutdown_timeout,
        },
    }
    if storage_size is not None:
        cfg["working-storage"] = {
            "type": "SSD",
            "size": storage_size,
        }
    if attach_project_disk:
        cfg["flags"] = ["attach-project-disk"]

    env_section: dict[str, Any] = {}
    if docker_image:
        env_section["docker"] = {"image": docker_image}
    if env_vars:
        env_section["vars"] = list(env_vars)
    if env_section:
        cfg["env"] = env_section

    if inputs:
        cfg["inputs"] = [{path: var} for path, var in inputs]
    if outputs:
        cfg["outputs"] = [{path: var} for path, var in outputs]
    return cfg


def write_job_config(config_dict: dict[str, Any], path: str | Path) -> Path:
    """Write DataSphere job config YAML cleanly to `path`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(config_dict, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def parse_job_id_from_output(output_text: str) -> str | None:
    """Extract created DataSphere job ID from CLI stdout/stderr."""
    match = _JOB_ID_RE.search(output_text)
    return match.group(1) if match else None


class DataSphereRunner:
    """Runner for executing GPU jobs on Yandex DataSphere (`g2.1` — 1x A100 80GB)."""

    def __init__(
        self,
        *,
        project_id: str | None = None,
        datasphere_bin: str | Path | None = None,
        local_root: str | Path | None = None,
        env: EnvSettings | None = None,
        yc_profile: str | None = None,
    ) -> None:
        self.env = env or load_env()
        self.project_id = project_id or self.env.datasphere_project_id
        if not self.project_id:
            raise ValueError("DATASPHERE_PROJECT_ID must be set in `.env` or passed explicitly.")
        self.datasphere_bin = resolve_datasphere_bin(datasphere_bin)
        self.local_root = Path(local_root).resolve() if local_root else find_repo_root()
        self.yc_profile = yc_profile

    def _build_env(self) -> dict[str, str]:
        run_env = os.environ.copy()
        yc_bin = Path.home() / "yandex-cloud" / "bin"
        if yc_bin.is_dir():
            path_parts = run_env.get("PATH", "").split(os.pathsep)
            yc_bin_str = str(yc_bin)
            if yc_bin_str not in path_parts:
                run_env["PATH"] = f"{yc_bin_str}{os.pathsep}{run_env['PATH']}" if run_env.get("PATH") else yc_bin_str
        for key, val in self.env.to_env_map().items():
            run_env.setdefault(key, val)
        if self.env.yc_oauth_token:
            run_env.setdefault("YC_OAUTH_TOKEN", self.env.yc_oauth_token)
        if self.env.yc_iam_token:
            run_env.setdefault("YC_IAM_TOKEN", self.env.yc_iam_token)
        return run_env

    def _base_cli_args(self) -> list[str]:
        args = [self.datasphere_bin]
        if self.env.yc_oauth_token:
            args.extend(["-t", self.env.yc_oauth_token])
        if self.yc_profile:
            args.extend(["--profile", self.yc_profile])
        return args

    def check_auth(self) -> DataSphereAuthStatus:
        """Verify Yandex Cloud / DataSphere authentication by querying the configured project."""
        cmd = [*self._base_cli_args(), "project", "get", "--id", self.project_id, "--format", "json"]
        proc = subprocess.run(
            cmd,
            cwd=self.local_root,
            env=self._build_env(),
            text=True,
            capture_output=True,
            timeout=30.0,
        )
        combined = f"{proc.stdout}\n{proc.stderr}".strip()
        if proc.returncode == 0:
            method = (
                "YC_IAM_TOKEN"
                if self.env.yc_iam_token
                else ("YC_OAUTH_TOKEN" if self.env.yc_oauth_token else "yc_cli")
            )
            return DataSphereAuthStatus(
                authenticated=True,
                project_id=self.project_id,
                auth_method=method,
                raw_output=combined,
            )
        lines = [line.strip() for line in combined.splitlines() if line.strip() and line.strip() != ">"]
        detail_line = next((line for line in lines if line.startswith("details = ")), None)
        return DataSphereAuthStatus(
            authenticated=False,
            project_id=self.project_id,
            raw_output=combined,
            error=detail_line or (lines[-1] if lines else f"Exit code {proc.returncode}"),
        )

    def list_jobs(self) -> str:
        """List recent jobs in the DataSphere project."""
        cmd = [*self._base_cli_args(), "project", "job", "list", "-p", self.project_id]
        proc = subprocess.run(
            cmd,
            cwd=self.local_root,
            env=self._build_env(),
            text=True,
            capture_output=True,
            timeout=30.0,
        )
        if proc.returncode != 0:
            raise DataSphereRunnerError(f"Failed to list jobs: {proc.stderr or proc.stdout}")
        return proc.stdout.strip()

    def download_job_files(
        self,
        job_id: str,
        output_dir: str | Path,
        *,
        with_logs: bool = True,
        with_diagnostics: bool = False,
    ) -> Path:
        """Download outputs and logs of a completed DataSphere job."""
        target = Path(output_dir)
        target.mkdir(parents=True, exist_ok=True)
        cmd = [
            *self._base_cli_args(),
            "project",
            "job",
            "download-files",
            "--id",
            job_id,
            "--output-dir",
            str(target),
        ]
        if with_logs:
            cmd.append("--with-logs")
        if with_diagnostics:
            cmd.append("--with-diagnostics")
        proc = subprocess.run(
            cmd,
            cwd=self.local_root,
            env=self._build_env(),
            text=True,
            capture_output=True,
            timeout=300.0,
        )
        if proc.returncode != 0:
            raise DataSphereRunnerError(f"Failed to download job {job_id} files: {proc.stderr or proc.stdout}")
        return target

    def cancel_job(self, job_id: str, *, graceful: bool = True) -> None:
        """Cancel a running DataSphere job."""
        cmd = [*self._base_cli_args(), "project", "job", "cancel", "--id", job_id]
        if graceful:
            cmd.append("--graceful")
        subprocess.run(cmd, cwd=self.local_root, env=self._build_env(), check=False, timeout=30.0)

    def run_job(
        self,
        *,
        name: str,
        desc: str,
        remote_command: str,
        include_artifacts: Sequence[str] = (),
        outputs: Sequence[tuple[str, str]] = (),
        docker_image: str = DEFAULT_DOCKER_IMAGE,
        cloud_instance_types: Sequence[str] = DEFAULT_INSTANCE_TYPES,
        storage_size: str | None = None,
        install_colab_deps: bool = False,
        stream_to_stdout: bool = True,
        timeout: float | None = None,
    ) -> JobExecutionResult:
        """Bundle repo, generate job YAML targeting `g2.1`, run via `datasphere project job execute`, and stream logs."""
        bundle_rel = "artifacts/_ds_repo_bundle.tar.gz"
        build_repo_bundle(
            self.local_root,
            self.local_root / bundle_rel,
            include_artifacts=include_artifacts,
            include_env=False,
        )

        # Persistent DataSphere project disk workspace & cached virtualenv
        setup_lines = [
            "set -euo pipefail",
            'export DS_WORK="${DS_PROJECT_HOME}/math-reasoning-grpo"',
            'export GDRIVE_ROOT="$DS_WORK"',
            'export HF_HOME="${DS_PROJECT_HOME}/hf_cache"',
            'export PIP_CACHE_DIR="${DS_PROJECT_HOME}/pip_cache"',
            'mkdir -p "$DS_WORK" "$HF_HOME" "$PIP_CACHE_DIR" "$DS_WORK/logs"',
            'tar -xzf "${REPO_BUNDLE}" -C "$DS_WORK"',
            'cd "$DS_WORK"',
            'if printenv PYTHONPATH >/dev/null 2>&1; then',
            '  export PYTHONPATH="$DS_WORK:$PYTHONPATH"',
            'else',
            '  export PYTHONPATH="$DS_WORK"',
            'fi',
        ]
        if install_colab_deps:
            setup_lines.extend(
                [
                    'if [ ! -f "${DS_PROJECT_HOME}/venv/bin/python" ]; then',
                    '  python3 -m venv --system-site-packages "${DS_PROJECT_HOME}/venv"',
                    "fi",
                    'source "${DS_PROJECT_HOME}/venv/bin/activate"',
                    'pip install --quiet --upgrade pip uv',
                    'uv pip install -r "$DS_WORK/requirements-colab.txt"',
                ]
            )
        else:
            setup_lines.extend(
                [
                    'if [ -f "${DS_PROJECT_HOME}/venv/bin/activate" ]; then',
                    '  source "${DS_PROJECT_HOME}/venv/bin/activate"',
                    "fi",
                ]
            )
        setup_lines.append(remote_command.strip())
        full_cmd = "\n".join(setup_lines)

        run_env = self._build_env()
        secret_vars = [v for v in DEFAULT_SECRET_VARS if v in run_env and run_env[v]]

        cfg_dict = build_job_config_dict(
            name=name,
            desc=desc,
            cmd=full_cmd,
            inputs=[(bundle_rel, "REPO_BUNDLE")],
            outputs=outputs,
            env_vars=secret_vars,
            docker_image=docker_image,
            cloud_instance_types=cloud_instance_types,
            storage_size=storage_size,
            attach_project_disk=True,
        )
        cfg_rel = f"artifacts/_ds_job_{name}.yaml"
        cfg_path = write_job_config(cfg_dict, self.local_root / cfg_rel)

        log_dir = self.local_root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"datasphere_{name}_{time.strftime('%Y%m%d_%H%M%S')}.log"

        cli_cmd = [
            *self._base_cli_args(),
            "project",
            "job",
            "execute",
            "-p",
            self.project_id,
            "-c",
            str(cfg_path),
        ]

        start_ts = time.monotonic()
        captured_lines: list[str] = []
        proc = subprocess.Popen(
            cli_cmd,
            cwd=self.local_root,
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        with log_path.open("w", encoding="utf-8") as logf:
            assert proc.stdout is not None
            for line in proc.stdout:
                captured_lines.append(line)
                logf.write(line)
                logf.flush()
                if stream_to_stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()

        rc = proc.wait(timeout=timeout)
        elapsed = round(time.monotonic() - start_ts, 2)
        full_stdout = "".join(captured_lines)
        job_id = parse_job_id_from_output(full_stdout)

        return JobExecutionResult(
            returncode=rc,
            job_id=job_id,
            config_path=str(cfg_path),
            log_path=str(log_path),
            stdout=full_stdout,
            duration_seconds=elapsed,
            outputs=[out_path for out_path, _ in outputs],
        )

    def run_smoke_test(
        self,
        *,
        instance_type: str | None = None,
        instance_types: Sequence[str] = ("g1.1", "g1.2"),
    ) -> JobExecutionResult:
        """Run a ~1-minute DataSphere GPU smoke test checking VRAM, sm_70, fp16 matmul, disk & secrets."""
        smoke_cmd = (
            "nvidia-smi\n"
            "python3 -c \"\n"
            "import json, os, shutil, torch\n"
            "has_cuda = torch.cuda.is_available()\n"
            "cap = '.'.join(str(x) for x in torch.cuda.get_device_capability(0)) if has_cuda else None\n"
            "fp16_ok = False\n"
            "if has_cuda:\n"
            "    a = torch.randn(128, 128, device='cuda', dtype=torch.float16)\n"
            "    b = torch.randn(128, 128, device='cuda', dtype=torch.float16)\n"
            "    fp16_ok = bool((a @ b).isfinite().all().item())\n"
            "ds_home = os.environ.get('DS_PROJECT_HOME')\n"
            "free_gb = round(shutil.disk_usage(ds_home).free / (1024**3), 2) if ds_home and os.path.exists(ds_home) else None\n"
            "info = {\n"
            "  'cuda': has_cuda,\n"
            "  'device_count': torch.cuda.device_count() if has_cuda else 0,\n"
            "  'device': torch.cuda.get_device_name(0) if has_cuda else None,\n"
            "  'capability': cap,\n"
            "  'vram_gb': round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if has_cuda else 0.0,\n"
            "  'bf16': torch.cuda.is_bf16_supported() if has_cuda else False,\n"
            "  'fp16_matmul_ok': fp16_ok,\n"
            "  'hf_token_present': bool(os.environ.get('HF_TOKEN')),\n"
            "  'wandb_key_present': bool(os.environ.get('WANDB_API_KEY')),\n"
            "  'gemini_key_present': bool(os.environ.get('GEMINI_API_KEY')),\n"
            "  'ds_project_home': ds_home,\n"
            "  'disk_free_gb': free_gb,\n"
            "}\n"
            "print('DATASPHERE_SMOKE_OK', json.dumps(info))\n"
            "open(os.environ['SMOKE_OUT'], 'w').write(json.dumps(info, indent=2))\n"
            "\""
        )
        chosen_types = (instance_type,) if instance_type else tuple(instance_types)
        safe_label = "-".join(t.replace(".", "-") for t in chosen_types)
        return self.run_job(
            name=f"smoke-{safe_label}",
            desc=f"1-minute {'/'.join(chosen_types)} grant, fp16 & secret smoke test",
            remote_command=smoke_cmd,
            outputs=[("job_outputs/smoke_result.json", "SMOKE_OUT")],
            cloud_instance_types=chosen_types,
            storage_size=None,
            install_colab_deps=False,
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.utils.datasphere_runner",
        description="Run and manage Yandex DataSphere GPU Jobs (`g1.1` / `g1.2` V100).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="Verify Yandex DataSphere auth & project access.")
    sub.add_parser("list", help="List DataSphere jobs in project.")

    p_smoke = sub.add_parser("smoke", help="Run 1-minute DataSphere GPU smoke test.")
    p_smoke.add_argument(
        "--instance-type",
        default=None,
        help="Explicit DataSphere instance type (default: tries g1.1 then g1.2).",
    )

    p_run = sub.add_parser("run", help="Run a custom command on DataSphere GPU.")
    p_run.add_argument("--name", required=True)
    p_run.add_argument("--desc", default="DataSphere GPU job")
    p_run.add_argument("--cmd", required=True)
    p_run.add_argument("--instance-type", default="g1.1", help="DataSphere instance type (default: g1.1).")
    p_run.add_argument("--install-deps", action="store_true")
    p_run.add_argument("--include", nargs="*", default=[])

    p_dl = sub.add_parser("download", help="Download outputs & logs for a job ID.")
    p_dl.add_argument("--id", required=True)
    p_dl.add_argument("--output-dir", default="job_outputs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    runner = DataSphereRunner()

    if args.command == "check":
        st = runner.check_auth()
        print(
            json.dumps(
                {
                    "authenticated": st.authenticated,
                    "project_id": st.project_id,
                    "auth_method": st.auth_method,
                    "error": st.error,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if st.authenticated else 2

    if args.command == "list":
        print(runner.list_jobs())
        return 0

    if args.command == "smoke":
        res = runner.run_smoke_test(instance_type=args.instance_type)
        print(f"Exit: {res.returncode}, Job ID: {res.job_id}, Duration: {res.duration_seconds}s")
        return res.returncode

    if args.command == "run":
        res = runner.run_job(
            name=args.name,
            desc=args.desc,
            remote_command=args.cmd,
            include_artifacts=args.include,
            cloud_instance_types=(args.instance_type,),
            install_colab_deps=args.install_deps,
        )
        print(f"Exit: {res.returncode}, Job ID: {res.job_id}, Duration: {res.duration_seconds}s")
        return res.returncode

    if args.command == "download":
        saved = runner.download_job_files(args.id, args.output_dir)
        print(f"Downloaded to {saved}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
