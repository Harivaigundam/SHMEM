"""Phase 1 Scaffold Verification Gate.

Verifies:
1. Core package imports cleanly with zero optional cloud/ML/graph SDKs installed.
2. Package metadata and Clean Architecture ring subpackages exist.
3. Ring dependency direction is respected (Ring 1 never imports Ring 2/3;
   Ring 2 never imports Ring 3).
4. Central configuration blueprint exists and parses cleanly.
"""

from __future__ import annotations

import ast
from pathlib import Path

import shmemgraph
from shmemgraph import adapters, application, domain

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "shmemgraph"


def _collect_imports(directory: Path) -> list[tuple[Path, str]]:
    """Return (file_path, imported_module) pairs for all Python files under directory."""
    found: list[tuple[Path, str]] = []
    for py_file in sorted(directory.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.append((py_file, alias.name))
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.append((py_file, node.module))
    return found


def test_package_imports_with_zero_optional_sdks() -> None:
    assert isinstance(shmemgraph.__version__, str)
    assert shmemgraph.__version__ != ""
    assert domain is not None
    assert application is not None
    assert adapters is not None


def test_ring1_domain_has_no_outer_ring_or_sdk_imports() -> None:
    forbidden_prefixes = (
        "shmemgraph.application",
        "shmemgraph.adapters",
        "google",
        "redis",
        "onnxruntime",
        "langgraph",
        "sqlite3",
    )
    violations = [
        (path.relative_to(REPO_ROOT), mod)
        for path, mod in _collect_imports(SRC_ROOT / "domain")
        if mod.startswith(forbidden_prefixes)
    ]
    assert violations == [], f"Ring 1 boundary violations: {violations}"


def test_ring2_application_does_not_import_ring3_adapters() -> None:
    violations = [
        (path.relative_to(REPO_ROOT), mod)
        for path, mod in _collect_imports(SRC_ROOT / "application")
        if mod.startswith("shmemgraph.adapters")
    ]
    assert violations == [], f"Ring 2 boundary violations: {violations}"


def test_default_memory_yaml_exists() -> None:
    config_path = REPO_ROOT / "agent_config" / "memory.yaml"
    assert config_path.is_file()
    content = config_path.read_text(encoding="utf-8")
    assert "memory:" in content
    assert "force_high_sensitivity_tags:" in content
    assert "recall_deadline_ms: 150" in content
