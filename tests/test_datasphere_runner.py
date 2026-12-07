"""CPU-only unit tests for `DataSphereRunner` (`datasphere` YAML schema, bundling, auth & jobs)."""

from __future__ import annotations

import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from datasphere.config import parse_config

from src.utils.config import EnvSettings
from src.utils.datasphere_runner import (
    DEFAULT_DOCKER_IMAGE,
    DEFAULT_INSTANCE_TYPES,
    DataSphereRunner,
    build_job_config_dict,
    build_repo_bundle,
    parse_job_id_from_output,
    write_job_config,
)


def test_build_job_config_validates_against_official_datasphere_parser(tmp_path: Path) -> None:
    assert DEFAULT_INSTANCE_TYPES == ("g1.1",)
    bundle = tmp_path / "artifacts" / "repo.tar.gz"
    bundle.parent.mkdir(parents=True)
    bundle.write_bytes(b"fake")

    cfg_dict = build_job_config_dict(
        name="smoke-g1-1",
        desc="Test job",
        cmd="echo ${REPO_BUNDLE} ${DS_PROJECT_HOME} ${SMOKE_OUT}",
        inputs=[(str(bundle), "REPO_BUNDLE")],
        outputs=[("job_outputs/smoke.json", "SMOKE_OUT")],
        env_vars=["HF_TOKEN"],
        docker_image=DEFAULT_DOCKER_IMAGE,
        cloud_instance_types=["g1.1"],
        storage_size="200GB",
        attach_project_disk=True,
    )
    cfg_path = write_job_config(cfg_dict, tmp_path / "job.yaml")

    # Validate directly with official `datasphere.config.parse_config`
    import os

    os.environ["HF_TOKEN"] = "hf_dummy_for_schema_test"
    parsed = parse_config(cfg_path)
    assert parsed.name == "smoke-g1-1"
    assert parsed.cloud_instance_types == ["g1.1"]
    assert parsed.attach_project_disk is True
    assert parsed.working_storage.size_gb == 200
    assert parsed.env.vars == {"HF_TOKEN": "hf_dummy_for_schema_test"}
    assert parsed.env.docker_image.url == DEFAULT_DOCKER_IMAGE


def test_build_repo_bundle_excludes_venv_and_includes_selected_artifacts(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src" / "utils").mkdir(parents=True)
    (repo / "configs").mkdir(parents=True)
    (repo / "artifacts" / "processed").mkdir(parents=True)
    (repo / ".venv" / "lib").mkdir(parents=True)

    (repo / "src" / "utils" / "config.py").write_text("# cfg\n", encoding="utf-8")
    (repo / "configs" / "grpo.yaml").write_text("bf16: true\n", encoding="utf-8")
    (repo / "requirements-colab.txt").write_text("vllm\n", encoding="utf-8")
    (repo / "artifacts" / "processed" / "train.jsonl").write_text("{}\n", encoding="utf-8")
    (repo / ".venv" / "lib" / "big.py").write_text("x = 1\n", encoding="utf-8")
    (repo / ".env").write_text("HF_TOKEN=secret\n", encoding="utf-8")

    out_tar = tmp_path / "bundle.tar.gz"
    build_repo_bundle(
        repo,
        out_tar,
        include_artifacts=["artifacts/processed/train.jsonl"],
        include_env=False,
    )

    with tarfile.open(out_tar, "r:gz") as tf:
        names = set(tf.getnames())

    assert "src/utils/config.py" in names
    assert "configs/grpo.yaml" in names
    assert "requirements-colab.txt" in names
    assert "artifacts/processed/train.jsonl" in names
    assert ".env" not in names
    assert not any(".venv" in n for n in names)


def test_parse_job_id_and_check_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_job_id_from_output("2026-12-02 INFO created job `bt1abc123xyz`") == "bt1abc123xyz"
    assert parse_job_id_from_output("no job id here") is None

    fake_bin = tmp_path / "datasphere"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    env = EnvSettings(
        gemini_api_key="dummy",
        datasphere_project_id="bt1ie6sfc1hfmaifsc4r",
        yc_oauth_token="y0_dummy_oauth",
    )
    runner = DataSphereRunner(datasphere_bin=fake_bin, local_root=tmp_path, env=env)

    monkeypatch.setattr(
        "src.utils.datasphere_runner.subprocess.run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout='{"id": "bt1ie6sfc1hfmaifsc4r"}', stderr=""),
    )
    st = runner.check_auth()
    assert st.authenticated is True
    assert st.auth_method == "YC_OAUTH_TOKEN"
    assert st.project_id == "bt1ie6sfc1hfmaifsc4r"
