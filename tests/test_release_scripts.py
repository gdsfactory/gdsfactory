"""Stdlib-only release checks; all wheel subprocesses are mocked.

Can run directly with python tests/test_release_scripts.py, without pytest's
conftest, importing gdsfactory, building an extension, or installing anything.
"""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import smoke_wheel
import verify_release


def write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class VerifyReleaseTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.fixture()

    def fixture(self, version: str = "10.0.0rc2", cargo: str = "10.0.0-rc.2") -> None:
        write(self.root, "pyproject.toml", f'[project]\nversion = "{version}"\n')
        write(
            self.root,
            "Cargo.toml",
            f'[package]\nname = "gdsf-python"\nversion = "{cargo}"\n',
        )
        write(
            self.root,
            "Cargo.lock",
            'version = 4\n[[package]]\nname = "unrelated"\nversion = "0.1.0"\n'
            f'[[package]]\nname = "gdsf-python"\nversion = "{cargo}"\n',
        )
        write(
            self.root, "python/gdsfactory/_version.py", f'__version__ = "{version}"\n'
        )

    def test_supported_versions(self) -> None:
        for version, cargo in (
            ("10.0.0", "10.0.0"),
            ("9.32.1", "9.32.1"),
            ("0.0.0", "0.0.0"),
            ("10.0.0a0", "10.0.0-alpha.0"),
            ("10.0.0b12", "10.0.0-beta.12"),
            ("10.0.0rc2", "10.0.0-rc.2"),
        ):
            with self.subTest(version=version):
                self.assertEqual(verify_release.cargo_version(version), cargo)
                self.fixture(version, cargo)
                self.assertEqual(verify_release.verify_release(root=self.root), version)
                self.assertEqual(
                    verify_release.verify_release(tag=f"v{version}", root=self.root),
                    version,
                )

    def test_unsupported_versions(self) -> None:
        for version in (
            "10.0",
            "10.0.0.1",
            "v10.0.0",
            "10.0.0-rc.2",
            "10.0.0RC2",
            "10.0.0rc",
            "10.0.0dev1",
            "10.0.0.dev1",
            "10.0.0.post1",
            "10.0.0+local",
            "1!10.0.0",
            "10.00.0",
            "10.0.0rc02",
            " 10.0.0",
            "10.0.0\n",
            "",
            None,
            10,
        ):
            with self.subTest(version=version):
                with self.assertRaisesRegex(ValueError, "Unsupported release version"):
                    verify_release.cargo_version(version)
        self.fixture("10.0.0.dev1")
        with self.assertRaisesRegex(ValueError, "Unsupported release version"):
            verify_release.verify_release(root=self.root)

    def test_mismatched_versions(self) -> None:
        for name, old, new in (
            ("Cargo.toml", "10.0.0-rc.2", "10.0.0"),
            ("Cargo.toml", "gdsf-python", "wrong-package"),
            ("Cargo.lock", "10.0.0-rc.2", "10.0.0-rc.1"),
            ("python/gdsfactory/_version.py", "10.0.0rc2", "10.0.0rc1"),
        ):
            with self.subTest(name=name):
                self.fixture()
                path = self.root / name
                path.write_text(
                    path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8"
                )
                with self.assertRaisesRegex(ValueError, "expected .*found"):
                    verify_release.verify_release(root=self.root)

    def test_tag_is_exact(self) -> None:
        for tag in (
            "",
            "10.0.0rc2",
            "v10.0.0-rc.2",
            "v10.0.0rc1",
            "refs/tags/v10.0.0rc2",
        ):
            with self.subTest(tag=tag):
                with self.assertRaisesRegex(ValueError, "Release tag"):
                    verify_release.verify_release(tag=tag, root=self.root)

    def test_missing_sources_fail_closed(self) -> None:
        for name in (
            "pyproject.toml",
            "Cargo.toml",
            "Cargo.lock",
            "python/gdsfactory/_version.py",
        ):
            with self.subTest(name=name):
                self.fixture()
                (self.root / name).unlink()
                with self.assertRaises(FileNotFoundError):
                    verify_release.verify_release(root=self.root)

    def test_lock_requires_one_local_root_package(self) -> None:
        entry = '[[package]]\nname = "gdsf-python"\nversion = "10.0.0-rc.2"\n'
        for text in (
            "version = 4\n",
            entry * 2,
            entry + 'source = "registry+example"\n',
        ):
            with self.subTest(text=text):
                write(self.root, "Cargo.lock", text)
                with self.assertRaisesRegex(ValueError, "exactly one local"):
                    verify_release.verify_release(root=self.root)

    def test_version_file_is_parsed_not_executed(self) -> None:
        write(
            self.root,
            "python/gdsfactory/_version.py",
            'raise RuntimeError("must never execute")\n__version__: str = "10.0.0rc2"\n',
        )
        self.assertEqual(verify_release.verify_release(root=self.root), "10.0.0rc2")
        for text in (
            "",
            '__version__ = str("10.0.0rc2")',
            '__version__ = "10.0.0" + "rc2"',
            "__version__ = 10",
            '__version__ = "10.0.0rc2"\n__version__ = "10.0.0rc2"',
            'if True:\n    __version__ = "10.0.0rc2"',
            "__version__: str",
        ):
            with self.subTest(text=text):
                write(self.root, "python/gdsfactory/_version.py", text)
                with self.assertRaisesRegex(ValueError, "literal __version__ string"):
                    verify_release.verify_release(root=self.root)

    def test_cli_stdout_and_inferred_root(self) -> None:
        self.assertEqual(verify_release.ROOT, ROOT)
        for args in ([], ["--tag", "v10.0.0rc2"]):
            stdout, stderr = io.StringIO(), io.StringIO()
            with mock.patch.object(verify_release, "ROOT", self.root):
                with (
                    contextlib.redirect_stdout(stdout),
                    contextlib.redirect_stderr(stderr),
                ):
                    result = verify_release.main(args)
            self.assertEqual(result, 0)
            self.assertEqual(stdout.getvalue(), "10.0.0rc2\n")
            self.assertEqual(stderr.getvalue(), "")

    def test_cli_errors_are_stderr_only(self) -> None:
        for name, text in (
            ("pyproject.toml", "[project]\n"),
            ("Cargo.toml", "not toml"),
            ("python/gdsfactory/_version.py", "__version__ = ("),
        ):
            with self.subTest(name=name):
                self.fixture()
                write(self.root, name, text)
                stdout, stderr = io.StringIO(), io.StringIO()
                with mock.patch.object(verify_release, "ROOT", self.root):
                    with (
                        contextlib.redirect_stdout(stdout),
                        contextlib.redirect_stderr(stderr),
                    ):
                        result = verify_release.main([])
                self.assertEqual(result, 1)
                self.assertEqual(stdout.getvalue(), "")
                self.assertIn("Release verification failed:", stderr.getvalue())


class SmokeWheelTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.dist = self.root / "artifacts with spaces"
        self.dist.mkdir()
        self.wheel = self.dist / "gdsfactory-10.0.0rc2-cp312-abi3-any.whl"
        self.wheel.write_bytes(b"synthetic wheel: subprocesses must be mocked")

    def test_selection_requires_exactly_one_wheel(self) -> None:
        (self.dist / "notes.txt").write_text("ignored", encoding="utf-8")
        self.assertEqual(smoke_wheel.select_wheel(self.dist), self.wheel)
        with self.assertRaisesRegex(ValueError, "does not exist"):
            smoke_wheel.select_wheel(self.root / "missing")
        second = self.dist / "other.whl"
        second.touch()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            smoke_wheel.select_wheel(self.dist)
        second.unlink()
        self.wheel.unlink()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            smoke_wheel.select_wheel(self.dist)
        self.wheel.mkdir()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            smoke_wheel.select_wheel(self.dist)

    def test_cross_platform_interpreter_path(self) -> None:
        venv = self.root / "venv"
        self.assertEqual(
            smoke_wheel.venv_python(venv, "nt"), venv / "Scripts/python.exe"
        )
        self.assertEqual(smoke_wheel.venv_python(venv, "posix"), venv / "bin/python")

    def test_environment_discards_host_python_and_pip_overrides(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "PATH": "keep",
                "SYSTEMROOT": "keep-windows",
                "PYTHONPATH": "checkout",
                "PYTHONHOME": "host",
                "PYTHONOPTIMIZE": "2",
                "VIRTUAL_ENV": "host",
                "PIP_TARGET": "checkout",
                "PIP_PREFIX": "host",
                "PIP_REQUIREMENT": "dev.txt",
                "PIP_CONFIG_FILE": "host-config",
                "PIP_NO_DEPS": "1",
            },
            clear=True,
        ):
            self.assertEqual(
                smoke_wheel.isolated_environment(),
                {
                    "PATH": "keep",
                    "SYSTEMROOT": "keep-windows",
                    "PIP_CONFIG_FILE": os.devnull,
                },
            )

    def test_commands_use_current_python_exact_wheel_and_isolated_cwd(self) -> None:
        with mock.patch.object(smoke_wheel.subprocess, "run") as run:
            smoke_wheel.smoke_wheel(self.dist, "10.0.0rc2", root=self.root)
        self.assertEqual(run.call_count, 4)
        calls = run.call_args_list
        work = calls[0].kwargs["cwd"]
        self.assertTrue(work.is_absolute())
        self.assertFalse(work.is_relative_to(self.root))
        self.assertFalse(work.is_relative_to(ROOT))
        venv = work / "venv"
        python = str(smoke_wheel.venv_python(venv))
        self.assertEqual(
            calls[0].args[0], [sys.executable, "-I", "-m", "venv", str(venv)]
        )
        self.assertEqual(
            calls[1].args[0],
            [
                python,
                "-I",
                "-m",
                "pip",
                "--isolated",
                "--disable-pip-version-check",
                "--no-input",
                "install",
                "--only-binary=:all:",
                str(self.wheel),
            ],
        )
        self.assertEqual(
            calls[2].args[0], [python, "-I", "-m", "pip", "--isolated", "check"]
        )
        self.assertEqual(
            calls[3].args[0],
            [
                python,
                "-I",
                "-c",
                smoke_wheel.SMOKE_CODE,
                "10.0.0rc2",
                str(venv),
            ],
        )
        for call in calls:
            self.assertEqual(call.kwargs["cwd"], work)
            self.assertIs(call.kwargs["check"], True)
            self.assertGreater(call.kwargs["timeout"], 0)
            self.assertLessEqual(call.kwargs["timeout"], 600)
            self.assertFalse(call.kwargs.get("shell", False))
            self.assertEqual(call.kwargs["env"]["PIP_CONFIG_FILE"], os.devnull)
        self.assertFalse(work.exists(), "temporary environment must be cleaned up")
        self.assertEqual(
            self.wheel.read_bytes(), b"synthetic wheel: subprocesses must be mocked"
        )

    def test_missing_wheel_and_empty_version_do_not_start_subprocesses(self) -> None:
        with mock.patch.object(smoke_wheel.subprocess, "run") as run:
            with self.assertRaises(ValueError):
                smoke_wheel.smoke_wheel(self.dist, "", root=self.root)
            self.wheel.unlink()
            with self.assertRaises(ValueError):
                smoke_wheel.smoke_wheel(self.dist, "10.0.0rc2", root=self.root)
        run.assert_not_called()

    def test_temporary_directory_inside_checkout_is_rejected(self) -> None:
        with mock.patch.object(smoke_wheel.tempfile, "TemporaryDirectory") as temporary:
            temporary.return_value.__enter__.return_value = str(self.root / "temp")
            with mock.patch.object(smoke_wheel.subprocess, "run") as run:
                with self.assertRaisesRegex(ValueError, "inside the checkout"):
                    smoke_wheel.smoke_wheel(self.dist, "10.0.0rc2", root=self.root)
        run.assert_not_called()

    def test_subprocess_failure_stops_and_cleans_up(self) -> None:
        for error in (
            subprocess.CalledProcessError(1, ["mock-python"]),
            subprocess.TimeoutExpired(["mock-python"], 120),
        ):
            for step in range(4):
                with self.subTest(error=type(error), step=step):
                    with mock.patch.object(
                        smoke_wheel.subprocess,
                        "run",
                        side_effect=[None] * step + [error],
                    ) as run:
                        with self.assertRaises(type(error)):
                            smoke_wheel.smoke_wheel(
                                self.dist, "10.0.0rc2", root=self.root
                            )
                    self.assertEqual(run.call_count, step + 1)
                    self.assertFalse(run.call_args.kwargs["cwd"].exists())

    def test_cli_contract(self) -> None:
        with mock.patch.object(smoke_wheel, "smoke_wheel") as smoke:
            self.assertEqual(smoke_wheel.main(["--expected-version", "10.0.0rc2"]), 0)
        smoke.assert_called_once_with(Path("dist"), "10.0.0rc2")
        stderr = io.StringIO()
        with mock.patch.object(
            smoke_wheel, "smoke_wheel", side_effect=ValueError("missing wheel")
        ):
            with contextlib.redirect_stderr(stderr):
                result = smoke_wheel.main(
                    [
                        "--wheel-dir",
                        str(self.dist),
                        "--expected-version",
                        "10.0.0rc2",
                    ]
                )
        self.assertEqual(result, 1)
        self.assertIn("Wheel smoke failed: missing wheel", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
