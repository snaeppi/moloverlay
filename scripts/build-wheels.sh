#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/dist}"
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-13.0}"

if [ "$#" -gt 0 ]; then
  PYTHONS=("$@")
else
  PYTHONS=("3.11" "3.12" "3.13" "3.14")
fi

TAG_OS="macosx_${MACOSX_DEPLOYMENT_TARGET/./_}_arm64"
TMP_DIR="$(mktemp -d)"
STAGE_DIR="$TMP_DIR/dist"
trap 'rm -rf "$TMP_DIR"' EXIT

mkdir -p "$STAGE_DIR"

echo "Building sdist..."
uv build --sdist --out-dir "$STAGE_DIR"
SDIST="$(ls -1 "$STAGE_DIR"/*.tar.gz)"

for py in "${PYTHONS[@]}"; do
  echo "Building wheel for Python $py (MACOSX_DEPLOYMENT_TARGET=$MACOSX_DEPLOYMENT_TARGET)..."
  uv build --wheel --python "$py" --out-dir "$STAGE_DIR"
done

echo "Verifying sdist contents and self-contained build..."
tar -tzf "$SDIST" | grep -qE '^moloverlay-[^/]+/CMakeLists\.txt$'
tar -tzf "$SDIST" | grep -qE '^moloverlay-[^/]+/cmake/embed_metal\.cmake$'
tar -tzf "$SDIST" | grep -qE '^moloverlay-[^/]+/LICENSE$'
tar -tzf "$SDIST" | grep -qE '^moloverlay-[^/]+/THIRD_PARTY_LICENSES$'
tar -tzf "$SDIST" | grep -qE '^moloverlay-[^/]+/docs/pypi\.md$'
tar -tzf "$SDIST" | grep -qE '^moloverlay-[^/]+/src/moloverlay/kernels\.metal$'
tar -tzf "$SDIST" | grep -qE '^moloverlay-[^/]+/src/moloverlay/py\.typed$'
if tar -tzf "$SDIST" | grep -qE '(^|/)(tests|benchmarks|\.venv|\.agents|\.audit|\.claude|\.github|\.mypy_cache|\.pytest_cache)/'; then
  echo "ERROR: sdist contains excluded directory" >&2
  exit 1
fi
echo "Running twine check --strict on staged artifacts..."
uvx twine check --strict "$STAGE_DIR"/*.tar.gz "$STAGE_DIR"/*.whl
mkdir -p "$TMP_DIR/sdist-src" "$TMP_DIR/sdist-wheel"
tar -xzf "$SDIST" -C "$TMP_DIR/sdist-src"
SDIST_DIR="$(find "$TMP_DIR/sdist-src" -mindepth 1 -maxdepth 1 -type d)"
uv build --wheel --python "${PYTHONS[0]}" --out-dir "$TMP_DIR/sdist-wheel" "$SDIST_DIR"

for py in "${PYTHONS[@]}"; do
  cp_tag="cp${py/./}"
  WHL="$(ls -1 "$STAGE_DIR"/moloverlay-*-"${cp_tag}-${cp_tag}-${TAG_OS}".whl)"
  echo "Verifying $WHL..."

  CONTENTS="$(unzip -Z1 "$WHL")"
  for required in "moloverlay/__init__.py" "moloverlay/_overlay.py" "moloverlay/_shapeset.py" "moloverlay/py.typed" "moloverlay/_core.pyi" "licenses/LICENSE" "licenses/THIRD_PARTY_LICENSES"; do
    echo "$CONTENTS" | grep -q "$required" || {
      echo "ERROR: $WHL missing $required" >&2
      exit 1
    }
  done
  echo "$CONTENTS" | grep -qE '^moloverlay/_core\..*\.so$' || {
    echo "ERROR: $WHL missing compiled _core extension" >&2
    exit 1
  }
  if echo "$CONTENTS" | grep -qE '\.(mm|metal)$'; then
    echo "ERROR: $WHL bundles C++/Metal source files" >&2
    exit 1
  fi

  UNPACK="$TMP_DIR/unpack-$py"
  mkdir -p "$UNPACK"
  unzip -q "$WHL" -d "$UNPACK"
  SO_FILE="$(ls -1 "$UNPACK"/moloverlay/_core.*.so)"

  DEPS="$(otool -L "$SO_FILE" | tail -n +2 | awk '{print $1}')"
  echo "$DEPS" | while IFS= read -r dep; do
    case "$dep" in
      /System/Library/Frameworks/*|/usr/lib/*) ;;
      *)
        echo "ERROR: non-system link dependency in $SO_FILE: $dep" >&2
        exit 1
        ;;
    esac
  done
  vtool -show-build "$SO_FILE" | grep -q "minos $MACOSX_DEPLOYMENT_TARGET" || {
    echo "ERROR: unexpected minos in $SO_FILE" >&2
    exit 1
  }

  SMOKE_VENV="$TMP_DIR/venv-smoke-$py"
  uv venv --python "$py" "$SMOKE_VENV"
  uv pip install --python "$SMOKE_VENV/bin/python" "$WHL"
  (
    cd /tmp
    "$SMOKE_VENV/bin/python" -c "import moloverlay; name = moloverlay.device_name(); assert name.startswith('Apple'), name; assert moloverlay.__version__, moloverlay.__version__; print('smoke OK:', moloverlay.__version__, name)"
    "$SMOKE_VENV/bin/moloverlay" --version
  )

  TEST_VENV="$TMP_DIR/venv-test-$py"
  uv venv --python "$py" "$TEST_VENV"
  uv pip install --python "$TEST_VENV/bin/python" "${WHL}[rdkit]" "pytest>=8"
  (
    cd /tmp
    "$TEST_VENV/bin/python" -m pytest -q "$ROOT/tests"
  )
done

mkdir -p "$OUT_DIR"
cp "$STAGE_DIR"/moloverlay-*.tar.gz "$STAGE_DIR"/moloverlay-*.whl "$OUT_DIR/"
echo "All wheels and sdist verified in $OUT_DIR"
