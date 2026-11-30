# Alpine runtime decision

Accepted 30 November 2026, subject to final default-image and remote CI verification.

The selected base is python:3.12-alpine3.24@sha256:c5ba3deef00c7758561a0f03c26f44f10589263d40e732b8748e0d1f38f6dd89.
The verified candidate image ID is sha256:044aeb22ce2b64ad56ff1f62308df156ded1af318ecae6ed3ee26c920e90c8e8.

| Updated runtime | HIGH | CRITICAL | Bytes | Smoke |
|---|---:|---:|---:|---|
| Trixie | 53 | 0 | 472426124 | Passed |
| Bookworm | 94 | 2 | 481794632 | Passed |
| Alpine 3.24.4 | 0 | 0 | 382157212 | Passed |

The saved reports were inspected directly. Each runtime audit contains 62 Python
distributions and zero findings. Alpine removes 90,268,912 bytes (19.1%) relative
to Trixie. The user verified 147 tests, 92.78% coverage, Bandit, Ruff, dependency
consistency, isolated API smoke and persistence after recreation.

Evidence directories on the verification workstation are
C:UsersdellAppDataLocalTemp
ag-security-8970-23998,
C:UsersdellAppDataLocalTemp
ag-security-10747-5659 and
C:UsersdellAppDataLocalTemp
ag-security-11573-5262 respectively.
Preserve JSON reports, inventories and image identifiers with release evidence.

## Native compatibility

Alpine uses musl. Installation requires binary wheels, so unavailable compatible
wheels fail the build instead of silently compiling against builder libraries.
Builder and runtime share the same updated base. The builder installs no extra
native OS libraries or compiler toolchain. Only the virtual environment is copied.
Python's native runtime libraries come from the official base and APK packages.
Qdrant Local persistence and NumPy, tokenizer, TLS and compiled dependency imports
must be exercised after every dependency/base update. Optional ML dependencies
outside requirements.txt need independent musl qualification.

## DNS and update handling

The inventory command ran apk info -v inside a container with --network none.
That is a plausible source of index-fetch DNS warnings. Saved package inventory
contains package output, but the supplied evidence directories have no stderr
transcript, so attribution of the original warnings cannot be proven.
Inventory now uses apk --no-network info -v.
The final Dockerfile adds an explicit apk --no-cache update before upgrade,
joined with &&. Failed refresh or upgrade stops the build. This final change
requires a fresh default build, smoke, audit and scan.

## CI and security policy

Quality runs on Windows and Ubuntu with Python 3.12 and 85% minimum coverage.
Security builds one runtime, exercises its immutable image ID and exports that
same image for scanning with configuration-digest verification. The installed
Linux inventory feeds pip-audit without dependency re-resolution. Trivy gates
HIGH/CRITICAL including unfixed findings. Reports upload with always().
Require both quality matrix checks and Security verification in branch protection;
an old standalone Docker check name needs adjustment by the repository owner.

## Updates and limitations

Resolve a supported official Python 3.12 Alpine digest and review its provenance.
Update PYTHON_BASE in Dockerfile. Build with --pull --no-cache to refresh APK
security patches. Run both quality platforms, isolated smoke/persistence, installed
package audit and Trivy. Record image/base digests, package revisions, database
timestamp and byte size. Promote only after all checks succeed. Rebuild on
distribution security releases and refresh the base digest for Python updates.
Digest pinning fixes base provenance; APK updates and transitive dependency
resolution can change the produced runtime. Preserve inventories per build.

Scans reflect published advisories and package identification at scan time.
They do not prove exploitability or absence of undisclosed issues. HIGH/CRITICAL
selection leaves lower-severity advisories outside this release gate. Embedded
native components may have incomplete scanner coverage. Trusted Qdrant storage,
authentication and application protections remain operational requirements.

Final default-image and remote CI results are pending. On 30 November the Docker
engine pipe was absent in the agent environment.
