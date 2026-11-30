"""Capture and verify evidence for one local Linux runtime image."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory


def output(*args):
    return subprocess.check_output(args, text=True, encoding="utf-8")


SETUPTOOLS_PATHS = r"""
import os
import re
import zipfile
from pathlib import Path

package = re.compile(r"^(setuptools|pkg_resources|setuptools[-.].*\.(dist-info|egg-info|whl))$", re.I)
def inspect_manifest(label, content):
    for line in content.splitlines():
        if line.lower().startswith(b"setuptools=="):
            print(label, line.decode())

for root in ("/usr", "/opt", "/app"):
    for parent, directories, files in os.walk(root):
        for name in directories + files:
            if package.fullmatch(name):
                print(Path(parent, name))
        for name in files:
            path = Path(parent, name)
            if name == "vendor.txt":
                inspect_manifest(path, path.read_bytes())
            elif path.suffix in {".whl", ".egg", ".zip"} and zipfile.is_zipfile(path):
                with zipfile.ZipFile(path) as archive:
                    for member in archive.namelist():
                        if member.endswith("/vendor.txt"):
                            inspect_manifest(f"{path}!{member}", archive.read(member))
                        elif member.endswith(("/METADATA", "/__init__.py")) and any(
                            package.fullmatch(part) for part in member.split("/")[:-1]
                        ):
                            print(f"{path}!{member}")
"""


def inventory(image, directory):
    run = ["docker", "run", "--rm", "--network", "none", "--user", "0", image]
    expression = (
        "from importlib.metadata import distributions; "
        "print('\\n'.join(sorted(d.metadata['Name']+'=='+d.version for d in distributions())))"
    )
    pins = set()
    for name, python in [
        ("venv", "/opt/venv/bin/python"),
        ("global", "/usr/local/bin/python"),
    ]:
        installed = output(*run, python, "-I", "-c", expression)
        (directory / f"{name}.txt").write_text(installed, encoding="utf-8")
        pins.update(installed.split())
    if not pins:
        raise ValueError("Empty Python inventory")
    (directory / "runtime.txt").write_text(
        "\n".join(sorted(pins)) + "\n", encoding="utf-8"
    )
    release = output(*run, "cat", "/etc/os-release")
    (directory / "os-release.txt").write_text(release, encoding="utf-8")
    if "ID=alpine" in release.splitlines():
        packages = output(*run, "apk", "--no-network", "info", "-v")
    else:
        packages = output(
            *run,
            "dpkg-query",
            "-W",
            "-f",
            "${binary:Package}\t${Version}\t${source:Package}\n",
        )
    (directory / "packages.txt").write_text(packages, encoding="utf-8")
    # pip can vendor setuptools without installing top-level distribution metadata.
    locations = output(*run, "python", "-I", "-c", SETUPTOOLS_PATHS)
    (directory / "setuptools-paths.txt").write_text(locations, encoding="utf-8")
    if locations.strip():
        raise ValueError("Unexpected setuptools paths in image; inspect inventory")


def audit(directory):
    pins = directory / "runtime.txt"
    report = directory / "audit.json"
    report.unlink(missing_ok=True)
    status = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip_audit",
            "--strict",
            "--no-deps",
            "--disable-pip",
            "-r",
            pins,
            "-f",
            "json",
            "-o",
            report,
        ],
        check=False,
    ).returncode
    if not report.exists():
        sys.exit("Dependency audit infrastructure failure: missing report")
    packages = json.loads(report.read_bytes())["dependencies"]

    def normalize(pin):
        return re.sub(r"[-_.]+", "-", pin.split("==")[0].lower()), pin.split("==")[1]

    if any("skip_reason" in p for p in packages) or {
        normalize(f"{p['name']}=={p['version']}") for p in packages
    } != {normalize(pin) for pin in pins.read_text().splitlines()}:
        sys.exit("Incomplete dependency audit")
    findings = [(p["name"], v["id"]) for p in packages for v in p["vulns"]]
    for package, advisory in findings:
        print(package, advisory)
    if findings:
        sys.exit("Dependency vulnerabilities detected")
    if status:
        sys.exit("Dependency audit infrastructure failure")


def scan_archive(archive, directory, config_id):
    report = directory / "trivy.json"
    report.unlink(missing_ok=True)
    if subprocess.run(["trivy", "image", "--download-db-only"], check=False).returncode:
        sys.exit("Trivy database download failed")
    status = subprocess.run(
        [
            "trivy",
            "image",
            "--skip-db-update",
            "--input",
            archive,
            "--scanners",
            "vuln",
            "--severity",
            "HIGH,CRITICAL",
            "--ignore-unfixed=false",
            "--exit-code",
            "42",
            "--format",
            "json",
            "--output",
            report,
        ],
        check=False,
    ).returncode
    if status not in (0, 42):
        sys.exit(f"Trivy scanner infrastructure failure (exit {status})")
    if not report.is_file():
        sys.exit("Incomplete Trivy scan: missing report")
    data = json.loads(report.read_bytes())
    results = data.get("Results", [])
    metadata = data.get("Metadata", {})
    distro = metadata.get("OS", {}).get("Family")
    types = {r.get("Type") for r in results}
    if (
        metadata.get("ImageID") != config_id
        or distro not in {"debian", "alpine"}
        or not {distro, "python-pkg"} <= types
    ):
        sys.exit(
            "Incomplete Trivy scan: expected image config ID, OS and Python results"
        )
    subprocess.run(["trivy", "convert", "--format", "table", report], check=True)
    findings = any(r.get("Vulnerabilities") for r in results)
    if findings != (status == 42):
        sys.exit("Inconsistent Trivy status and report")
    if findings:
        print("HIGH or CRITICAL vulnerabilities detected", file=sys.stderr)
        sys.exit(42)


def scan(image, directory):
    # Some Docker stores identify images by manifest digest, Trivy by config digest.
    # Export by the same immutable ID used by the smoke test and verify the config.
    with TemporaryDirectory(prefix="rag-image-") as scratch:
        archive = Path(scratch) / "runtime.tar"
        subprocess.run(["docker", "image", "save", "-o", archive, image], check=True)
        with tarfile.open(archive) as saved:
            (manifest,) = json.load(saved.extractfile("manifest.json"))
            config = saved.extractfile(manifest["Config"]).read()
        config_id = "sha256:" + hashlib.sha256(config).hexdigest()
        (directory / "image-config.id").write_text(config_id + "\n", encoding="utf-8")
        scan_archive(archive, directory, config_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["inventory", "audit", "scan"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.operation == "audit":
        audit(args.directory)
    else:
        image_id = (args.directory / "image.id").read_text().strip()
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
            sys.exit("Invalid image ID")
        if args.operation == "inventory":
            inventory(image_id, args.directory)
        else:
            scan(image_id, args.directory)
