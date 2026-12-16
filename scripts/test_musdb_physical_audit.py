"""Tests executable discovery without MUSDB audio or model assets."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import musdb_physical_audit as audit
else:
    import musdb_physical_audit as audit


def make_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("synthetic executable placeholder", encoding="utf-8")
    path.chmod(0o755)
    return path


class UuzBinaryDiscoveryTests(unittest.TestCase):
    def test_explicit_override_takes_precedence_over_workspace_build(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "workspace"
            override = make_executable(Path(temp) / "custom" / ("uuz.exe" if os.name == "nt" else "uuz"))
            workspace_binary = make_executable(
                root / "target" / "release" / ("uuz.exe" if os.name == "nt" else "uuz")
            )

            resolved = audit.resolve_uuz_binary(override, project_root=root)

            self.assertEqual(resolved, override.resolve())
            self.assertNotEqual(resolved, workspace_binary.resolve())

    def test_automatic_discovery_prefers_release_workspace_binary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "workspace"
            name = "uuz.exe" if os.name == "nt" else "uuz"
            release = make_executable(root / "target" / "release" / name)
            make_executable(root / "target" / "debug" / name)

            resolved = audit.resolve_uuz_binary(project_root=root)

            self.assertEqual(resolved, release.resolve())

    def test_automatic_discovery_falls_back_to_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "workspace"
            path_binary = make_executable(Path(temp) / "bin" / ("uuz.exe" if os.name == "nt" else "uuz"))
            with patch.object(audit.shutil, "which", return_value=str(path_binary)):
                resolved = audit.resolve_uuz_binary(project_root=root)

            self.assertEqual(resolved, path_binary.resolve())

    def test_missing_default_binary_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(audit.shutil, "which", return_value=None):
                with self.assertRaisesRegex(SystemExit, "Could not locate the uuz executable") as error:
                    audit.resolve_uuz_binary(project_root=Path(temp) / "workspace")

            self.assertIn("cargo build --release -p uuz", str(error.exception))
            self.assertIn("--uuz-bin <path>", str(error.exception))

    def test_missing_explicit_override_has_clear_error(self):
        with patch.object(audit.shutil, "which", return_value=None):
            with self.assertRaisesRegex(SystemExit, "--uuz-bin does not name an executable"):
                audit.resolve_uuz_binary(Path("missing-uuz-binary"))


if __name__ == "__main__":
    unittest.main()
