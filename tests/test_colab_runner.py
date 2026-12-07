"""Unit tests for `ColabRunner` archive creation, CLI wrapping, and Drive mount handling."""

from __future__ import annotations

import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.utils.colab_runner import ColabRunner, create_repo_archive


def test_create_repo_archive_excludes_venv_and_caches(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src" / "utils").mkdir(parents=True)
    (repo / "configs").mkdir(parents=True)
    (repo / ".venv" / "lib").mkdir(parents=True)
    (repo / "__pycache__").mkdir(parents=True)

    (repo / "src" / "utils" / "config.py").write_text("# cfg\n", encoding="utf-8")
    (repo / "configs" / "grpo.yaml").write_text("bf16: true\n", encoding="utf-8")
    (repo / ".env").write_text("GEMINI_API_KEY=secret\n", encoding="utf-8")
    (repo / ".venv" / "lib" / "huge.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "__pycache__" / "config.cpython-312.pyc").write_bytes(b"pyc")

    archive_path = tmp_path / "out.tar.gz"
    create_repo_archive(repo, archive_path, include_env=True)

    with tarfile.open(archive_path, "r:gz") as tf:
        names = set(tf.getnames())

    assert "src/utils/config.py" in names
    assert "configs/grpo.yaml" in names
    assert ".env" in names
    assert not any(".venv" in n for n in names)
    assert not any("__pycache__" in n for n in names)


def test_check_connection_parses_cli_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "colab"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    runner = ColabRunner(colab_bin=fake_bin, local_root=tmp_path)

    def fake_run_cli(args: list[str], **_kwargs: object) -> SimpleNamespace:
        cmd = args[0]
        if cmd == "whoami":
            return SimpleNamespace(returncode=0, stdout="Email:         user@example.com\n", stderr="")
        if cmd == "usage":
            return SimpleNamespace(
                returncode=0,
                stdout="Current balance: 185.59 compute units\nUsage rate: 0.00/hr\n",
                stderr="",
            )
        if cmd == "sessions":
            return SimpleNamespace(returncode=0, stdout="[colab] No active sessions found on server.\n", stderr="")
        raise AssertionError(f"Unexpected cmd: {args}")

    monkeypatch.setattr(runner, "_run_cli", fake_run_cli)
    status = runner.check_connection()
    assert status.email == "user@example.com"
    assert status.compute_units == 185.59
    assert status.usage_rate == "0.00/hr"
    assert status.active_sessions == []


def test_mount_drive_detects_auth_required_without_hanging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = tmp_path / "colab"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    runner = ColabRunner(colab_bin=fake_bin, local_root=tmp_path)
    monkeypatch.setattr(
        runner,
        "run_python",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="NOT_MOUNTED\n", stderr=""),
    )

    class _FakePopen:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.pid = 999999
            self.stdout = iter(
                [
                    "[colab] Mounting Google Drive...\n",
                    "[colab] REQUIRED: Google Drive Authorization needed.\n",
                    "https://accounts.google.com/o/oauth2/auth?client_id=123\n",
                    "Press Enter after you have granted access... ",
                ]
            )
            self._rc = 0

        def poll(self) -> int:
            return self._rc

        def wait(self, timeout: float | None = None) -> int:
            return self._rc

    monkeypatch.setattr("src.utils.colab_runner.subprocess.Popen", _FakePopen)
    monkeypatch.setattr("src.utils.colab_runner.os.killpg", lambda *_args: None)

    res = runner.mount_drive("smoke-a100", gdrive_root="/content/drive/MyDrive/proj", timeout=5.0)
    assert res.mounted is False
    assert res.auth_required is True
    assert res.auth_url == "https://accounts.google.com/o/oauth2/auth?client_id=123"


def test_start_session_passes_high_mem_and_retry_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = tmp_path / "colab"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    runner = ColabRunner(colab_bin=fake_bin, local_root=tmp_path)
    captured: dict[str, object] = {}

    def fake_run_cli(args: list[str], **kwargs: object) -> SimpleNamespace:
        captured["args"] = list(args)
        captured["extra_env"] = kwargs.get("extra_env")
        return SimpleNamespace(returncode=0, stdout="Session started\n", stderr="")

    monkeypatch.setattr(runner, "_run_cli", fake_run_cli)
    out = runner.start_session(
        "smoke-a100",
        gpu="A100",
        high_mem=True,
        assign_retries=1,
        retry_backoff=5.0,
    )
    assert out == "Session started"
    assert captured["args"] == ["new", "-s", "smoke-a100", "--gpu", "A100", "--high-mem"]
    assert captured["extra_env"] == {
        "COLAB_CLI_ASSIGN_RETRIES": "1",
        "COLAB_CLI_RETRY_BACKOFF": "5.0",
    }
