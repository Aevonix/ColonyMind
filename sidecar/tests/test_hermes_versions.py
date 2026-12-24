"""Hermes attachment and doctor share a release gate, including local builds."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

import pytest

from colonymind import doctor, init

REVISIONS = {
    "1.1.0": "064c0c9df2d1df27a813b5978bcd11fd757dcb2d",
    "1.1.1": "4f19896848cf7d09d934ec99c12f1c2e6c7de6ec",
}


@pytest.mark.parametrize("version,release,supported", [
    ("0.21.2", (0, 21, 2), False),
    ("0.21.3", (0, 21, 3), True),
    ("0.21.7", (0, 21, 7), True),
    ("0.22.0", (0, 22, 0), True),
    ("0.22.2", (0, 22, 2), True),
    ("0.22.2+local.example", (0, 22, 2), True),
    ("0.22.99+local.example", (0, 22, 99), True),
    ("0.23.0", (0, 23, 0), True),
    ("0.23.1", (0, 23, 1), True),
    ("0.23.1+local.example", (0, 23, 1), True),
    ("0.23.99+local.example", (0, 23, 99), True),
    ("0.24.0", (0, 24, 0), False),
    ("0.24.0+local.example", (0, 24, 0), False),
    ("1.0.0", (1, 0, 0), False),
    ("1.0.5", (1, 0, 5), False),
    ("1.0.6", (1, 0, 6), False),
    ("1.0.6+local.example", (1, 0, 6), False),
    ("1.0.7", (1, 0, 7), False),
    ("1.1.0rc1", (0, 0, 0), False),
    ("1.1.0", (1, 1, 0), True),
    ("1.1.0+local.example", (1, 1, 0), True),
    ("1.1.1rc1", (0, 0, 0), False),
    ("1.1.1", (1, 1, 1), True),
    ("1.1.1+local.example", (1, 1, 1), True),
    ("1.1.2", (1, 1, 2), False),
    ("1.1.2+local.example", (1, 1, 2), False),
    ("1.2.0", (1, 2, 0), False),
    ("0.0.0", (0, 0, 0), False),
    ("0.0.0+local.example", (0, 0, 0), False),
    ("", (0, 0, 0), False),
    ("unknown 0.22.2", (0, 0, 0), False),
    ("0.22.2+", (0, 0, 0), False),
])
def test_attachment_and_doctor_agree_on_hermes_release(monkeypatch, version, release, supported):
    python = Path(__file__)
    monkeypatch.setattr(init, "hermes_python_version", lambda _: version)
    monkeypatch.setattr(doctor, "_hermes_python", lambda: python)
    assert init.parse_version(version) == release
    assert init.hermes_version_supported(version) is supported
    if supported:
        assert init.resolve_hermes_python(str(python), None) == (python, version)
    else:
        with pytest.raises(init.InitError):
            init.resolve_hermes_python(str(python), None)
    assert doctor.check_hermes_version().status == (doctor.PASS if supported else doctor.FAIL)


@pytest.mark.parametrize("metadata,stamp,expected", [
    ("0.21.3", None, "0.21.3"),
    ("0.21.3", "0.24.0", "0.21.3"),
    ("0.0.0", "0.21.7", "0.21.7"),
    ("0.0.0", "0.22.2+local.example", "0.22.2+local.example"),
    ("0.0.0", "0.21.2", None),
    ("0.0.0", "0.23.0", "0.23.0"),
    ("0.0.0", "0.23.1", "0.23.1"),
    ("0.0.0", "0.24.0", None),
    ("0.0.0", "0.24.1", None),
    ("0.0.0", "1.1.0", "1.1.0"),
    ("1.0.6", "1.1.0", "1.1.0"),
    ("0.0.0", "1.1.1", "1.1.1"),
    ("1.0.6", "1.1.1", "1.1.1"),
    ("1.0.6", "1.1.2", None),
    ("1.0.6", "0.23.1", None),
    ("1.0.6", "1.0.6", None),
    ("1.0.6", "1.0.8", None),
    ("1.0.6", "1.0.0", None),
    ("1.0.6", "unreadable", None),
    ("1.0.6", None, None),
    ("1.1.0", None, "1.1.0"),
    ("1.1.1", None, "1.1.1"),
    ("0.0.0", None, None),
    ("0.0.0", "unreadable", None),
    ("0.0.0", "0.0.0", None),
])
@pytest.mark.parametrize("layout", ["checkout", "installer", "borrowed-root", "missing-root", "outside-root"])
def test_placeholder_metadata_uses_hermes_stamp(tmp_path, monkeypatch, metadata, stamp, expected, layout):
    home = tmp_path / "home" / ".hermes"
    checkout = home / "hermes-agent"
    if layout == "borrowed-root":
        checkout = tmp_path / "shared-checkout"
    checkout.mkdir(parents=True)
    prefix = checkout / "venv"
    workspace = checkout
    if layout != "checkout":
        # Stock install: the venv imports a snapshot without install-stamp.json.
        # PM records the owning checkout in this exact sibling inputs file.
        state = home / "installs" / hashlib.sha256(str(checkout.resolve()).encode()).hexdigest()[:16]
        generation = state / "environments" / "0123456789abcdef0123456789abcdef"
        prefix = generation / "venv"
        workspace = generation / "workspace"
        workspace.mkdir(parents=True)
        (state / "inputs").mkdir()
        if layout != "missing-root":
            root = tmp_path if layout == "outside-root" else checkout
            (state / "inputs" / ".project-root").write_text(str(root))
        if layout not in {"installer", "borrowed-root"} and metadata in {"0.0.0", "1.0.6"}:
            expected = None
    # Unrelated stamps must never rescue a missing/unreadable install stamp.
    for unrelated in (tmp_path, home):
        unrelated.mkdir(parents=True, exist_ok=True)
        (unrelated / "install-stamp.json").write_text('{"baseVersion": "0.21.3"}')
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(tmp_path))
    (prefix / "bin").mkdir(parents=True)
    python = prefix / "bin" / "python"
    python.touch()
    distribution = workspace / "hermes_agent.egg-info"
    distribution.mkdir()
    (distribution / "PKG-INFO").write_text(f"Name: hermes-agent\nVersion: {metadata}\n")
    package = workspace / "hermes_cli"
    package.mkdir()
    # The old lazy-attribute probe can only see the unstamped workspace.
    (package / "__init__.py").write_text('''
import json
from pathlib import Path
def __getattr__(name):
    if name != "__version__":
        raise AttributeError(name)
    path = Path(__file__).resolve().parents[1] / "install-stamp.json"
    try:
        return str(json.loads(path.read_text(encoding="utf-8-sig")).get("baseVersion") or "0.0.0")
    except (OSError, ValueError, AttributeError):
        return "0.0.0"
''')
    if stamp is not None:
        path = checkout / "install-stamp.json"
        if stamp == "unreadable":
            path.mkdir()  # read_text raises OSError regardless of the test user's permissions.
        else:
            path.write_text(json.dumps({"baseVersion": stamp, "commit": REVISIONS.get(stamp, "a" * 40),
                                        "updateMechanism": "self"}), encoding="utf-8-sig")
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        code = (f"import sys; sys.path.insert(0, {str(workspace)!r}); "
                f"sys.prefix = {str(prefix)!r}; " + command[-1])
        return subprocess.run([sys.executable, "-I", "-B", "-c", code],
                              capture_output=True, text=True, **kwargs)

    monkeypatch.setattr(init, "_run", run)
    monkeypatch.setattr(doctor, "_hermes_python", lambda: python)
    if expected is not None:
        assert init.resolve_hermes_python(str(python), None) == (python, expected)
        result = doctor.check_hermes_version()
        assert result.status == doctor.PASS and expected in result.detail
    else:
        with pytest.raises(init.InitError) as failure:
            init.resolve_hermes_python(str(python), None)
        assert init.SUPPORTED_HERMES_RANGE in str(failure.value)
        result = doctor.check_hermes_version()
        assert result.status == doctor.FAIL and result.detail == str(failure.value)
        if (stamp in {"0.21.2", "0.24.0", "0.24.1", "1.0.0", "1.1.2"}
                and layout in {"checkout", "installer", "borrowed-root"}):
            assert stamp in result.detail and init.SUPPORTED_HERMES_RANGE in result.detail
            assert f"Hermes {stamp} from Hermes install-stamp.json baseVersion" in result.detail
            assert f"hermes-agent metadata {metadata}" in result.detail
            assert "is outside the supported range" in result.detail
    if metadata not in {"0.0.0", "1.0.6"}:
        assert all("hermes_cli" not in command[-1] for command in commands)


def _source_checkout(tmp_path, monkeypatch, metadata):
    root = tmp_path / "hermes"
    (root / "hermes_cli").mkdir(parents=True)
    (root / "hermes_cli/__init__.py").touch()

    def run(command, **kwargs):
        if "m.version(" in command[-1]:
            return subprocess.CompletedProcess(command, 0, metadata + "\n", "")
        code = f"import sys; sys.path.insert(0, {str(root)!r}); " + command[-1]
        return subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, **kwargs)

    monkeypatch.setattr(init, "_run", run)
    monkeypatch.setattr(doctor, "_hermes_python", lambda: Path(sys.executable))
    return root


@pytest.mark.parametrize("revision,project,defaults,expected", [
    (REVISIONS["1.1.0"], b"shared", None, "1.1.0"),
    (REVISIONS["1.1.1"], b"shared", None, "1.1.1"),
    ("b" * 40, b"shared", b"1.1.1", None),  # Unknown HEAD must not fall back to export files.
    (None, b"shared", b"1.1.0", "1.1.0"),
    (None, b"shared", b"1.1.1", "1.1.1"),
    (None, b"shared", b"other", None),
    (None, b"shared", None, None),
    (None, b"other", b"1.1.1", None),
])
def test_unstamped_source_with_ambiguous_metadata(tmp_path, monkeypatch, revision, project, defaults, expected):
    root = _source_checkout(tmp_path, monkeypatch, "1.0.6")
    if revision:
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        (root / ".git/HEAD").write_text(revision + "\n")
    (root / "pyproject.toml").write_bytes(project)
    if defaults is not None:
        (root / "hermes_cli/config_defaults.py").write_bytes(defaults)
    monkeypatch.setattr(init, "HERMES_PROJECT_SHA256", hashlib.sha256(b"shared").hexdigest())
    monkeypatch.setattr(init, "HERMES_RELEASE_BY_DEFAULTS_SHA256", {
        hashlib.sha256(version.encode()).hexdigest(): version for version in REVISIONS
    })

    if expected:
        assert init.resolve_hermes_python(sys.executable, None)[1] == expected
        result = doctor.check_hermes_version()
        assert result.status == doctor.PASS and expected in result.detail
    else:
        with pytest.raises(init.InitError, match="cannot verify Hermes release"):
            init.resolve_hermes_python(sys.executable, None)
        assert doctor.check_hermes_version().status == doctor.FAIL


@pytest.mark.parametrize("metadata", ["0.0.0", "1.0.6"])
@pytest.mark.parametrize("version,commit", [
    ("1.1.0", REVISIONS["1.1.1"]),
    ("1.1.1", REVISIONS["1.1.0"]),
    ("1.1.1", "a" * 40),
])
def test_stamp_must_match_release_commit(tmp_path, monkeypatch, metadata, version, commit):
    root = _source_checkout(tmp_path, monkeypatch, metadata)
    stamp = {"baseVersion": version, "commit": commit, "updateMechanism": "self"}
    (root / "install-stamp.json").write_text(json.dumps(stamp))
    with pytest.raises(init.InitError, match="commit does not match the release"):
        init.resolve_hermes_python(sys.executable, None)
    assert doctor.check_hermes_version().status == doctor.FAIL


@pytest.mark.parametrize("defect", ["commit", "updateMechanism", "zero", "mechanism", "light", "stale-git"])
def test_stamp_provenance_required(tmp_path, monkeypatch, defect):
    root = _source_checkout(tmp_path, monkeypatch, "0.0.0")
    stamp = {"baseVersion": "0.22.7", "commit": "a" * 40, "updateMechanism": "self"}
    if defect in {"commit", "updateMechanism"}:
        stamp.pop(defect)
    elif defect == "zero":
        stamp["commit"] = "0" * 40
    elif defect == "mechanism":
        stamp["updateMechanism"] = "invented"
    elif defect == "light":
        stamp["payload"] = "light"
    else:
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "-c", "user.name=Test", "-c", "user.email=test@example.org",
                        "commit", "-q", "--allow-empty", "-m", "fixture"], check=True)
        stamp["source"] = "git"
    (root / "install-stamp.json").write_text(json.dumps(stamp))
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "install-stamp.json").write_text(json.dumps({"baseVersion": "0.22.7", "commit": "b" * 40,
                                                            "updateMechanism": "self"}))
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(foreign))

    with pytest.raises(init.InitError, match="no version could be read from Hermes' install stamp through") as exc:
        init.hermes_python_version(Path(sys.executable))
    assert init.SUPPORTED_HERMES_RANGE in str(exc.value)
