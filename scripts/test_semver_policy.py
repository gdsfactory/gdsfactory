"""Regression tests for the SDK compatibility baseline policy."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "policy", Path(__file__).with_name("semver-policy.py")
)
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class PolicyTests(unittest.TestCase):
    def run_policy(
        self,
        current: tuple[int, int, int, int, int],
        main: tuple[int, int, int, int, int],
        tags: tuple[str, ...] | list[str] = (),
    ) -> str:
        versions = {
            "": current,
            "origin/main": main,
            "first-11": (11, 0, 0, 2, 1),
            policy.BOOTSTRAP: (10, 0, 0, 2, 2),
            "sdk-v10.1.0": (10, 1, 0, 3, 0),
        }

        def fake_git(*args: str) -> str:
            if args[0] == "tag":
                return "\n".join(tags)
            if args[:2] == ("rev-parse", "HEAD"):
                return "head"
            if args[:2] == ("rev-list", "-n"):
                return "release-sha"
            if args[0] == "rev-list":
                return "old\nfirst-11\nhead"
            raise AssertionError(args)

        def fake_version(
            ref: str | None, file: str, section: str
        ) -> tuple[int, int, int, int, int]:
            if ref == "old":
                return versions[policy.BOOTSTRAP]
            return versions[ref or ""]

        with (
            tempfile.NamedTemporaryFile(mode="r+") as output,
            patch.dict(
                os.environ, {"GITHUB_OUTPUT": output.name, "GITHUB_BASE_REF": "main"}
            ),
            patch.object(policy, "git", side_effect=fake_git),
            patch.object(policy, "read_version", side_effect=fake_version),
        ):
            policy.main()
            return Path(output.name).read_text()

    def test_prerelease_versions_are_normalized(self) -> None:
        self.assertEqual(policy.version("10.0.0-rc.2"), policy.version("10.0.0rc2"))
        self.assertLess(policy.version("10.0.0rc2"), policy.version("10.0.0"))
        with self.assertRaises(ValueError):
            policy.version("10.invalid")

    def test_existing_major_checks_against_latest_release(self) -> None:
        result = self.run_policy((10, 2, 0, 3, 0), (10, 1, 0, 3, 0), ["sdk-v10.1.0"])
        self.assertIn("baseline=sdk-v10.1.0\ncheck=true", result)

    def test_first_major_bump_allows_break(self) -> None:
        result = self.run_policy((11, 0, 0, 2, 1), (10, 0, 0, 2, 2))
        self.assertIn("check=false", result)

    def test_later_changes_check_first_commit_of_new_major(self) -> None:
        result = self.run_policy((11, 0, 0, 2, 2), (11, 0, 0, 2, 1))
        self.assertIn("baseline=first-11\ncheck=true", result)

    def test_version_cannot_go_backwards(self) -> None:
        with self.assertRaises(ValueError):
            self.run_policy((9, 0, 0, 3, 0), (10, 0, 0, 2, 2))


if __name__ == "__main__":
    unittest.main()
