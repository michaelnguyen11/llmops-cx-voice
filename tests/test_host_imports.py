"""Host-side code never imports the GPU stack (CLAUDE.md hard rule): swift runs in its image."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "cx_voice"
FORBIDDEN = {"swift", "vllm", "trl", "unsloth"}


def _imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):  # any depth: a lazy import inside a function breaks the rule too
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def test_no_module_imports_the_gpu_stack() -> None:
    files = sorted(SRC.rglob("*.py"))
    assert files
    bad = {
        str(f.relative_to(SRC)): sorted(_imported_roots(ast.parse(f.read_text())) & FORBIDDEN)
        for f in files
    }
    assert {k: v for k, v in bad.items() if v} == {}


def test_the_scanner_catches_an_import() -> None:
    tree = ast.parse("def f():\n    import vllm\nfrom trl import SFTTrainer\n")
    assert _imported_roots(tree) & FORBIDDEN == {"vllm", "trl"}
