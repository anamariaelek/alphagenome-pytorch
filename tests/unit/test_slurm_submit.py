"""slurm/submit.sh: default job name when the first job argument is an option."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SUBMIT = ROOT / "slurm" / "submit.sh"


def dry_run(*args):
    env = {**os.environ, "AG_CLUSTER": "helix"}
    return subprocess.run(
        ["bash", str(SUBMIT), "--dry-run", "--cpu", *args],
        capture_output=True, text=True, env=env, cwd=ROOT,
    )


@pytest.mark.parametrize("job_args, expected_name", [
    # Reported bug: basename read --configs-only as its own option and failed.
    (["prepare_khrameeva", "--configs-only"], "prepare_khrameeva-configs-only"),
    (["prepare_brawand", "Pongo_abelii"], "prepare_brawand-Pongo_abelii"),
    (["prepare_khrameeva"], "prepare_khrameeva"),
])
def test_default_job_name(job_args, expected_name):
    res = dry_run(*job_args)
    assert res.returncode == 0, res.stderr
    assert "basename" not in res.stderr
    assert f"--job-name={expected_name}" in res.stdout


def test_default_job_name_finetune_config():
    res = dry_run("finetune_splice", "configs/khrameeva_hqpb_132kb_junctions.yaml")
    assert res.returncode == 0, res.stderr
    assert "--job-name=ft-khrameeva_hqpb_132kb_junctions" in res.stdout
