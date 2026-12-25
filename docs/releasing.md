# Release moloverlay

Build from a clean release checkout on Apple Silicon with [uv](https://docs.astral.sh/uv/) and the Xcode command line tools. Use a fresh output directory so it contains only the artifacts for the current release.

```sh
release_dir=$(mktemp -d)
OUT_DIR="$release_dir" ./scripts/build-wheels.sh
```

The build script produces a source distribution and macOS 13+ arm64 wheels for CPython 3.11 through 3.14. It checks the source distribution contents (including `docs/pypi.md` and `cmake/embed_metal.cmake`), runs `twine check --strict`, rebuilds a wheel from the source distribution, checks the installed files and native dependencies, and tests the wheels in clean environments (installing `[rdkit]`, so optional Parquet tests skip during wheel verification). The package description uses [docs/pypi.md](pypi.md) so it can be read without access to the GitHub repository.

## Publish to PyPI

Use an authorized PyPI publisher with a configured credential. Keep the artifacts from the verification step and publish them together. [uv publishing guide](https://docs.astral.sh/uv/guides/package/#publishing-your-package)

```sh
uv publish "$release_dir"/*.whl "$release_dir"/*.tar.gz
```

On an Apple Silicon Mac, install the published version in a clean environment. Pass `--only-binary=:all:` so a missing wheel fails the check. Replace `0.1.0` with the version you published.

```sh
release_check=$(mktemp -d)
python3 -m venv "$release_check"
"$release_check/bin/python" -m pip install --only-binary=:all: 'moloverlay==0.1.0'
"$release_check/bin/python" -c 'import moloverlay; print(moloverlay.device_name())'
"$release_check/bin/moloverlay" --version
```

After verifying the PyPI install, update the `pip install` commands in [README.md](../README.md), [Getting started](getting-started.md), and [Screening guide](screening.md) from GitHub URLs to PyPI.

## Submit to conda-forge

Use the published PyPI source distribution and its SHA-256 in the staged recipe. Target `osx-arm64` with macOS 13.0 deployment target (`c_stdlib_version: 13.0` and `MACOSX_DEPLOYMENT_TARGET: 13.0` in `conda_build_config.yaml`), C++20 Objective-C++ support, CMake, Ninja, `scikit-build-core`, and `nanobind`. Link Foundation and Metal from the macOS SDK, set `license: MIT AND BSD-3-Clause` with `license_file: [LICENSE, THIRD_PARTY_LICENSES]`, and note that cross-compiled builds skip `_core.pyi` generation via `NOT CMAKE_CROSSCOMPILING`. The installed package requires Python and NumPy. Keep RDKit and PyArrow optional.

Check `imports: [moloverlay]` and `moloverlay --version` in the recipe tests (CI builders have no Metal GPU). Run `moloverlay.device_name()` and the test suite after installing the built package on Apple Silicon with access to a Metal device. [Adding a conda-forge package](https://conda-forge.org/docs/maintainer/adding_pkgs/)
