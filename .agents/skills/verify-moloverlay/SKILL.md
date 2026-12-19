---
name: verify-moloverlay
description: Verify the moloverlay Python API, screening CLI, or HTTP service on real Apple Silicon. Use for changes to library preparation, hit ranking, pose scoring, alignment, custom ShapeQuery/ColorForceField/electrostatics workflows, or SDF export and viewer integration.
---

# Verify moloverlay

Use the installed `moloverlay` executable for CLI and service behavior, and public `moloverlay` imports for Python behavior. Read the [feature map](features/README.md) and follow the affected journeys. The existing CLI tests provide regression assertions for the same flows. [CLI tests](../../../tests/test_cli.py)

## Launch

Use an Apple Silicon Mac with macOS 13 or newer, `uv`, and the Xcode command line tools. The repository pins the development Python version in `.python-version`. Run the blocks in one Bash process from the checkout so the cleanup trap owns the scratch directory and any service it starts.

```bash
set -euo pipefail
MO_REPO=$(git rev-parse --show-toplevel)
cd "$MO_REPO"
MO_SKILL="$MO_REPO/.agents/skills/verify-moloverlay"
mkdir -p "$MO_REPO/.audit/verify-moloverlay"
MO_EVIDENCE=$(mktemp -d "$MO_REPO/.audit/verify-moloverlay/run.XXXXXXXX")
MO_TMP=${TMPDIR:-/tmp}
MO_WORK=$(mktemp -d "${MO_TMP%/}/moloverlay-verify.XXXXXXXX")
MO_PY="$MO_WORK/venv/bin/python"
MO_CLI="$MO_WORK/venv/bin/moloverlay"
unset MO_SERVER_PID MO_FIFO_PID MO_URL MO_CHX_STAGE MO_CHX_STAGE_OWNER

stop_child() {
  local pid=$1 result=0 waited=0
  if jobs -p | grep -Fx "$pid" >/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    kill -CONT "$pid" 2>/dev/null || true
  fi
  while jobs -p | grep -Fx "$pid" >/dev/null; do
    waited=1
    result=0
    wait "$pid" 2>/dev/null || result=$?
    if jobs -ps | grep -Fx "$pid" >/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
      kill -CONT "$pid" 2>/dev/null || true
      sleep 0.05
    fi
  done
  if (( ! waited )); then
    wait "$pid" 2>/dev/null || result=$?
  fi
  return "$result"
}

cleanup() {
  local result=0
  if [[ -n ${MO_SERVER_PID:-} ]]; then
    stop_child "$MO_SERVER_PID" || result=$?
    printf '%s\n' "$result" > "$MO_EVIDENCE/serve.exit"
    unset MO_SERVER_PID
  fi
  if [[ -n ${MO_FIFO_PID:-} ]]; then
    stop_child "$MO_FIFO_PID" || true
    unset MO_FIFO_PID
  fi
  if [[ -n ${MO_CHX_STAGE:-} && ${MO_CHX_STAGE_OWNER:-} == "$MO_WORK" && ! -L $MO_CHX_STAGE && -f $MO_CHX_STAGE/.moloverlay-verify-stage ]]; then
    rm -rf -- "$MO_CHX_STAGE"
  fi
  unset MO_CHX_STAGE MO_CHX_STAGE_OWNER
  rm -rf -- "$MO_WORK"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

record() {
  local label=$1 result=0
  shift
  printf '%q ' "$@" > "$MO_EVIDENCE/$label.command"
  printf '\n' >> "$MO_EVIDENCE/$label.command"
  /usr/bin/script -qe /dev/null /bin/sh -c '
    out=$1 err=$2
    shift 2
    exec "$@" > "$out" 2> "$err"
  ' moloverlay-verify "$MO_EVIDENCE/$label.stdout" "$MO_EVIDENCE/$label.stderr" \
    "$@" </dev/null >/dev/null || result=$?
  printf '%s\n' "$result" > "$MO_EVIDENCE/$label.exit"
  return "$result"
}

printf 'Evidence directory %s\n' "$MO_EVIDENCE"
git rev-parse HEAD > "$MO_EVIDENCE/revision.txt"
git status --short > "$MO_EVIDENCE/worktree-status.txt"
record launch-build env UV_PROJECT_ENVIRONMENT="$MO_WORK/venv" \
  SKBUILD_BUILD_DIR="$MO_WORK/build/{wheel_tag}" \
  uv sync --locked --no-editable --reinstall-package moloverlay --extra rdkit --extra parquet
record launch-seed "$MO_PY" "$MO_SKILL/scripts/seed.py" "$MO_WORK"
cp "$MO_WORK/query.sdf" "$MO_WORK/library.sdf" "$MO_EVIDENCE/"
record launch-prepare "$MO_CLI" prepare "$MO_WORK/library.sdf" "$MO_WORK/library.shapes"
```

Launch is ready when `launch-prepare.exit` is `0` and Doctor successfully opens and scores the resulting archive. Each run has a fresh wheel installation, native build directory, and input data. The HTTP journey starts its own loopback listener on an OS-assigned port.

## Doctor

Run this after Launch and when the installed CLI or Metal execution looks wrong. It checks the version against the checkout, verifies the import location, reopens the archive, and submits a self-score to the GPU. For a running service, also run the listener and health checks in the HTTP journey.

```bash
record doctor "$MO_PY" -c '
import math
import subprocess
import sys
import tomllib
from pathlib import Path
import moloverlay
from moloverlay import ShapeSet, device_name, score

cli, project, archive = sys.argv[1:]
expected = tomllib.loads(Path(project).read_text())["project"]["version"]
actual = subprocess.check_output([cli, "--version"], text=True, timeout=10).strip()
assert actual == expected, (actual, expected)
assert Path(moloverlay.__file__).is_relative_to(sys.prefix), moloverlay.__file__
gpu = device_name()
assert gpu.startswith("Apple"), gpu
library = ShapeSet.load(archive, mmap=True)
assert len(library) == 3, len(library)
sample = library[1]
value = float(score(sample, sample, scores_only=True).shape_tanimoto[0])
assert math.isclose(value, 1.0, abs_tol=1e-4), value
print(f"moloverlay {actual} on {gpu}, {len(library)} conformers, self-score {value:.6f}")
' "$MO_CLI" "$MO_REPO/pyproject.toml" "$MO_WORK/library.shapes"
cat "$MO_EVIDENCE/doctor.stdout"
```

## Drive

Run the matching recipe from the [feature map](features/README.md). `record` gives each short-lived command its own macOS PTY and preserves the raw stdout and stderr separately for machine-readable output. Use distinct labels when capturing multiple invocations. The long-lived `serve` command runs directly as a child of the same shell. When a journey starts more than one server instance in one shell, stop the earlier server (`stop_child "$MO_SERVER_PID" || true`, confirm its port stops responding, and unset `MO_SERVER_PID`) before starting the next with a distinct `serve.*.stderr` log file.

## Evidence

Use the printed `.audit/verify-moloverlay/run.XXXXXXXX/` path. Each recorded command writes `.command`, `.stdout`, `.stderr`, and `.exit`. Include the relevant feature ID and entry point in the handoff. Keep the original fixtures and the CSV, Parquet, SDF, or HTTP response used to check the outcome. Reopen generated archives with `ShapeSet.load` for `.shapes` libraries and `ShapeQuery.load` for `.sq` query archives, and parse exported SDF coordinates and score properties with RDKit. For viewer journeys, probe desktop/notebook prerequisites explicitly; when available, save the command log and a screenshot with the query and hit objects visible, and otherwise record the missing application as a blocked prerequisite.

Drive public entry points against the real Metal backend. Use mocks only at an existing external production boundary. If a journey uses a dry-run or test mode, check the affected files, requests, or other side effects explicitly. Record unmet preconditions and their attempted commands as failed journeys.

## Cleanup

The exit trap runs on success or failure. To confirm teardown before leaving the shell, run the following and check the journey's evidence files in the printed directory. For HTTP, the owned server must have exited and its port must stop responding.

```bash
MO_CLEANUP_CHX_STAGE=${MO_CHX_STAGE:-}
cleanup
test ! -e "$MO_WORK"
if [[ -n $MO_CLEANUP_CHX_STAGE ]]; then
  test ! -e "$MO_CLEANUP_CHX_STAGE"
  test ! -L "$MO_CLEANUP_CHX_STAGE"
fi
test -z "${MO_CHX_STAGE:-}"
test -z "${MO_CHX_STAGE_OWNER:-}"
test -s "$MO_EVIDENCE/revision.txt"
test -s "$MO_EVIDENCE/doctor.stdout"
printf 'Evidence retained in %s\n' "$MO_EVIDENCE"
unset MO_CLEANUP_CHX_STAGE
trap - EXIT INT TERM
```

## Helpers

Launch invokes `"$MO_PY" "$MO_SKILL/scripts/seed.py" "$MO_WORK"` to generate the SDF inputs with the run's locked RDKit. The fixture puts a translated copy of the query between two dissimilar molecules so a row-order shortcut or an unchanged exported pose fails the proof.
