"""Packaging checks: version, console script, and sdist contents.

These guard the install story a reviewer hits first — ``pip install``
from a checkout or an sdist, then ``voice-studio --version`` — so a
packaging regression (a version drift, a lost entry point, a bare
sdist) fails here instead of on someone else's machine.
"""

import subprocess
import sys
import tarfile
import tomllib
from importlib import metadata
from pathlib import Path

import pytest

from voice_studio import __version__

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_pyproject():
    with open(REPO_ROOT / "pyproject.toml", "rb") as f:
        declared = tomllib.load(f)["project"]["version"]
    assert __version__ == declared


def test_console_script_entry_point_registered():
    try:
        dist = metadata.distribution("voice-studio")
    except metadata.PackageNotFoundError:
        pytest.skip("voice-studio is not installed (run pip install -e .)")
    scripts = {ep.name: ep.value for ep in dist.entry_points if ep.group == "console_scripts"}
    assert scripts.get("voice-studio") == "voice_studio.cli:main"


def test_cli_version_flag(capsys):
    # argparse's version action raises SystemExit(0) after printing.
    with pytest.raises(SystemExit) as exc:
        from voice_studio.cli import main

        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_cli_version_flag_as_module():
    # `python -m voice_studio.cli --version` — the module entry point.
    proc = subprocess.run(
        [sys.executable, "-m", "voice_studio.cli", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert __version__ in proc.stdout


def test_manifest_lists_changelog_docs_examples():
    manifest = (REPO_ROOT / "MANIFEST.in").read_text()
    assert "CHANGELOG.md" in manifest
    assert "docs" in manifest
    assert "examples" in manifest
    assert (REPO_ROOT / "CHANGELOG.md").is_file()
    assert (REPO_ROOT / "docs" / "architecture.md").is_file()
    assert (REPO_ROOT / "examples" / "clone_demo.py").is_file()


def test_sdist_contents(tmp_path):
    pytest.importorskip("build", reason="python -m build is not installed")
    outdir = tmp_path / "dist"
    proc = subprocess.run(
        [sys.executable, "-m", "build", "--sdist", "--outdir", str(outdir)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    sdists = list(outdir.glob("*.tar.gz"))
    assert len(sdists) == 1
    with tarfile.open(sdists[0]) as tar:
        names = tar.getnames()
    prefix = f"voice_studio-{__version__}/"
    assert prefix + "CHANGELOG.md" in names
    assert prefix + "README.md" in names
    assert prefix + "LICENSE" in names
    assert prefix + "docs/architecture.md" in names
    assert prefix + "docs/narration-baseline.md" in names
    assert prefix + "examples/clone_demo.py" in names
    assert prefix + "examples/make_samples.py" in names
    assert prefix + "src/voice_studio/cli.py" in names
    # Generated sample audio is never shipped.
    assert not any(name.endswith(".wav") for name in names)
