"""Focused tests for the workflow's fail-closed Luna policy."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("model_gate", ROOT / ".agents" / "model_gate.py")
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ModelGateTests(unittest.TestCase):
    def test_accepts_available_luna_without_substitution(self) -> None:
        self.assertEqual(
            MODULE.require_exact_model(
                requested_model="gpt-6-luna",
                available_models={"gpt-6-luna", "gpt-6-astra"},
                selected_model="gpt-6-luna",
            ),
            "gpt-6-luna",
        )

    def test_rejects_missing_luna(self) -> None:
        with self.assertRaisesRegex(MODULE.ModelSelectionError, "unavailable"):
            MODULE.require_exact_model(
                requested_model="gpt-6-luna",
                available_models={"gpt-6-astra"},
            )

    def test_rejects_runtime_substitution(self) -> None:
        with self.assertRaisesRegex(MODULE.ModelSelectionError, "substitution denied"):
            MODULE.require_exact_model(
                requested_model="gpt-6-luna",
                available_models={"gpt-6-luna", "gpt-6-astra"},
                selected_model="gpt-6-astra",
            )


if __name__ == "__main__":
    unittest.main()
