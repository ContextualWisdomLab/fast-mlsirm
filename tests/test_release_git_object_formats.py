"""Exercise release source identity against native Git object and ref formats."""

import runpy
import subprocess
import sys
from pathlib import Path
import zipfile

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "ci"
LEG = "x86_64-unknown-linux-gnu-py3.12"
ENV = "container:fixture"


@pytest.fixture(params=[("sha1", "files"), ("sha1", "reftable"),
                        ("sha256", "files"), ("sha256", "reftable")])
def source(tmp_path, request, monkeypatch):
    # Isolate every Git command in the fixture and in the exercised code.
    for name in subprocess.check_output(
            ["git", "rev-parse", "--local-env-vars"], text=True).splitlines():
        monkeypatch.delenv(name, raising=False)
    object_format, ref_format = request.param
    repo = tmp_path / "source"
    init_help = subprocess.run(["git", "init", "-h"], capture_output=True, text=True)
    args = ["git", "init", "-q", f"--object-format={object_format}"]
    if "--ref-format" in init_help.stdout + init_help.stderr:
        args.append(f"--ref-format={ref_format}")
    elif ref_format == "reftable":
        pytest.skip("installed Git lacks native reftable initialization")
    subprocess.run([*args, str(repo)], check=True)
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "fast-mlsirm"\nversion = "1.0"\nrequires-python = ">=3.12"\n',
        encoding="utf-8",
    )
    (repo / "uv.lock").write_text("fixture", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=fixture",
                    "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture"], check=True)
    oid = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    assert len(oid) == (40 if object_format == "sha1" else 64)
    wheel = tmp_path / "fast_mlsirm-1.0-cp312-cp312-manylinux2014_x86_64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("fast_mlsirm-1.0.dist-info/METADATA",
                         "Name: fast-mlsirm\nVersion: 1.0\nRequires-Python: >=3.12\n")
        archive.writestr("fast_mlsirm-1.0.dist-info/WHEEL",
                         "Tag: cp312-cp312-manylinux2014_x86_64\n")
    return repo, oid, wheel


@pytest.mark.parametrize("case", ["runtime", "build", "bundle", "cargo",
                                  "requirements", "license", "notices", "scope"])
def test_release_source_identity(source, case, tmp_path, monkeypatch):
    repo, oid, wheel = source
    monkeypatch.syspath_prepend(str(SCRIPTS))
    transport = runpy.run_path(str(SCRIPTS / "release_artifact_transport.py"))

    if case == "runtime":
        capture = runpy.run_path(str(SCRIPTS / "capture_release_runtime.py"))["capture"]
        row = tmp_path / "empty.tsv"
        row.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="requires one build row"):
            capture(row, tmp_path, repo, tmp_path, oid)
        with pytest.raises(ValueError, match="checkout mismatch"):
            capture(row, tmp_path, repo, tmp_path, "0" * len(oid))
        with pytest.raises(ValueError, match="invalid release source SHA"):
            capture(row, tmp_path, repo, tmp_path, "a" * 63)
    elif case == "build":
        capture = runpy.run_path(str(SCRIPTS / "capture_release_build_scope.py"))["capture"]
        env = {"CARGO_RELEASE_LEG": "sdist", "CARGO_RELEASE_SHA": oid,
               "CARGO_BUILD_PASS": "first", "CARGO_BUILD_IMAGE": "wrong",
               "CARGO_BUILD_PYTHON": sys.executable}
        with pytest.raises(ValueError, match="container identity differs"):
            capture(repo, env)
        for bad in ("0" * len(oid), "a" * 63):
            with pytest.raises(ValueError, match="not bound to the release source"):
                capture(repo, {**env, "CARGO_RELEASE_SHA": bad})
    elif case == "bundle":
        assert transport["bundle_inventory"](wheel, LEG, oid, ENV)["source_sha"] == oid
        with pytest.raises(ValueError, match="lacks build identity"):
            transport["bundle_inventory"](wheel, LEG, "a" * 63, ENV)
    elif case == "cargo":
        with pytest.raises(ValueError, match="receipts do not cover all"):
            transport["verify_cargo_graph_closure"]([], repo, oid)
        for bad in ("0" * len(oid), "a" * 63):
            with pytest.raises(ValueError, match="source checkout mismatch"):
                transport["verify_cargo_graph_closure"]([], repo, bad)
    elif case == "requirements":
        transport["verify_distribution_requirements"](wheel, LEG, repo, oid)
        with pytest.raises(ValueError, match="lack exact source SHA"):
            transport["verify_distribution_requirements"](wheel, LEG, repo, "a" * 63)
    elif case == "license":
        report = {"source_sha": oid, "dependencies": [], "license_selections_sha256": ""}
        transport["verify_license_selection_report"](report, repo, oid)
        with pytest.raises(ValueError, match="differs from release source"):
            transport["verify_license_selection_report"](report, repo, "a" * 63)
    elif case == "notices":
        transport["verify_bundled_license_notices"]({}, repo, oid)
        with pytest.raises(ValueError, match="lack exact source SHA"):
            transport["verify_bundled_license_notices"]({}, repo, "a" * 63)
    else:
        assert transport["scope_identity"](wheel, LEG, repo, oid, ENV)["source_sha"] == oid
        with pytest.raises(ValueError, match="checkout mismatch"):
            transport["scope_identity"](wheel, LEG, repo, "0" * len(oid), ENV)
        with pytest.raises(ValueError, match="requires exact source"):
            transport["scope_identity"](wheel, LEG, repo, "a" * 63, ENV)

@pytest.mark.parametrize("case", ["requirements", "license", "notices"])
def test_mutable_hex_ref_is_not_source_commit(source, case):
    repo, oid, wheel = source
    # The other object format's full-width hex value can be a branch name.
    # Git accepts that name for show/ls-tree unless the caller verifies identity.
    ref = "a" * (64 if len(oid) == 40 else 40)
    subprocess.run(["git", "-C", str(repo), "branch", ref, oid], check=True)
    transport = runpy.run_path(str(SCRIPTS / "release_artifact_transport.py"))
    with pytest.raises(ValueError, match="source commit identity mismatch"):
        if case == "requirements":
            transport["verify_distribution_requirements"](wheel, LEG, repo, ref)
        elif case == "license":
            report = {"source_sha": ref, "dependencies": [], "license_selections_sha256": ""}
            transport["verify_license_selection_report"](report, repo, ref)
        else:
            transport["verify_bundled_license_notices"]({}, repo, ref)

