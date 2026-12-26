# Python with qgis.core: system python3 on Linux; on macOS the plugin's launcher,
# which runs a re-signed copy of QGIS.app's Python (the original can't load the engine)
qgis_python := if os() == "macos" { "sh plugin/enfilade/enfilade python" } else { "python3" }

default:
    @just --list

# Compile the engine (CPU and wgpu backends) into the project venv
build:
    uv sync --reinstall-package vga-core

# Compile the engine with the CUDA backend too (needs nvcc)
build-cuda:
    MATURIN_PEP517_ARGS="--features pyo3/extension-module,wgpu,gpu" uv sync --reinstall-package vga-core

# Package the plugin with the built engine: dist/enfilade-<version>-<platform>.zip
package *ARGS:
    uv run --no-sync scripts/package_plugin.py {{ARGS}}

# Engine tests
test:
    cargo test --release --manifest-path vga_core/Cargo.toml --features wgpu
    uv run --no-sync pytest tests

# Run the packaged plugin on a synthetic office and render it (demo/); needs QGIS
demo:
    {{qgis_python}} scripts/demo.py

# Plugin tests inside QGIS, on the copy that `just demo` unpacked
test-plugin:
    {{qgis_python}} tests/plugin_checks.py
