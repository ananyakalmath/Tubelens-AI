"""
Unit tests for scripts/train_classifier_v2.py (Prompt 22) - same
structural safety guarantees as V1's orchestration tests: test-set
isolation and full-training refusal.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_v2_orchestration_script_never_references_test_csv_as_a_string_literal():
    source = (PROJECT_ROOT / "scripts" / "train_classifier_v2.py").read_text()
    tree = ast.parse(source)

    docstring_node_ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                docstring_node_ids.add(id(body[0].value))

    code_level_literals = [
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstring_node_ids
    ]
    path_like_matches = [s for s in code_level_literals if s == "test.csv" or s.endswith("/test.csv")]
    assert not path_like_matches, path_like_matches


def test_v2_full_mode_is_refused_without_approval_flag():
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "train_classifier_v2.py"), "--mode", "full"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode != 0
    assert "refusing" in (result.stdout + result.stderr).lower()


def test_v2_writes_to_separate_checkpoint_root_from_v1():
    source = (PROJECT_ROOT / "scripts" / "train_classifier_v2.py").read_text()
    assert "classifier_v2" in source
    assert '"outputs/checkpoints/classifier/"' not in source
