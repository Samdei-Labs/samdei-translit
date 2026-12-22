"""Command-line behavior and API parity."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import samdei_translit as st


def run_cli(*args, input_text=None):
    return subprocess.run(
        [sys.executable, "-m", "samdei_translit", *args],
        input=input_text,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
        env=os.environ.copy(),
    )


class CommandLine(unittest.TestCase):
    def test_help_and_usage_errors(self):
        help_result = run_cli("--help")
        self.assertEqual(help_result.returncode, 0)
        self.assertIn("--max-candidates", help_result.stdout)
        self.assertIn("JSON Lines", help_result.stdout)
        self.assertEqual(run_cli("--version").stdout.strip(), "samdei-translit 0.1.6")

        for args in ((), ("bat", "--mode", "other"), ("bat", "--max-candidates", "21")):
            result = run_cli(*args)
            self.assertEqual(result.returncode, 2, result)
            self.assertIn("usage:", result.stderr)

    def test_single_json_matches_python_api_in_every_mode(self):
        engine = st.Transliterator(model=False)
        for mode in ("auto", "text", "name", "place"):
            result = run_cli(
                "Chan Sophea", "--mode", mode, "--max-candidates", "3",
                "--explain", "--json", "--no-model",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                json.loads(result.stdout),
                engine.candidates("Chan Sophea", mode=mode, max_candidates=3, explain=True),
            )
            self.assertEqual(result.stderr, "")

    def test_human_output_and_disabled_model_are_explicit(self):
        result = run_cli("bat", "--max-candidates", "2", "--explain", "--no-model")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("1. បាត់", result.stdout)
        self.assertIn("sources:", result.stdout)
        self.assertIn("Model: disabled", result.stdout)

    def test_installed_console_and_real_model_match_python_api(self):
        command = shutil.which("samdei-translit", path=str(Path(sys.executable).parent))
        self.assertIsNotNone(command)
        engine = st.Transliterator()
        for text, mode in (("bat", "auto"), ("Chan Sophea", "name"),
                           ("Phnom Penh", "place"), ("orkun 😊 bat −១២.៥០ riel", "text")):
            expected = engine.candidates(text, mode=mode, max_candidates=5, explain=True)
            result = subprocess.run(
                [command, text, "--mode", mode, "--max-candidates", "5", "--explain", "--json"],
                encoding="utf-8", capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), expected)
            self.assertTrue(expected["model_status"]["used"])

    def test_signed_literal_and_reserved_command_as_input(self):
        result = run_cli("--json", "--no-model", "--", "-12.50😊")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), st.Transliterator(model=False).candidates("-12.50😊"))
        result = run_cli("--json", "--no-model", "--", "register")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["input"], "register")

    def test_stdin_is_streamed_json_lines_and_continues_after_errors(self):
        inputs = "bat\n\norkun 😊\nbat -12.50 riel\n" + "a" * 500 + "\n"
        result = run_cli("-", "--no-model", input_text=inputs)
        self.assertEqual(result.returncode, 1)
        records = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(records), 5)
        self.assertEqual(records[0]["input"], "bat")
        self.assertEqual(records[1]["line"], 2)
        self.assertEqual(records[1]["error"]["type"], "invalid_input")
        self.assertEqual(records[2]["input"], "orkun 😊")
        self.assertEqual(records[3]["input"], "bat -12.50 riel")
        self.assertRegex(records[3]["candidates"][0]["text"], r"-១២\.៥០")
        self.assertEqual(records[4]["line"], 5)
        self.assertNotIn("a" * 100, result.stderr)
        self.assertIn("line 2", result.stderr)
        self.assertIn("line 5", result.stderr)

    def test_stream_recovers_from_invalid_utf8_and_oversized_line(self):
        result = subprocess.run(
            [sys.executable, "-m", "samdei_translit", "-", "--no-model"],
            input=b"bat\r\n\xff\n" + b"z" * 10_000 + b"\norkun",
            capture_output=True, check=False,
        )
        self.assertEqual(result.returncode, 1)
        records = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(records), 4)
        self.assertEqual(records[0]["input"], "bat")
        self.assertEqual(records[1]["line"], 2)
        self.assertEqual(records[1]["error"]["message"], "stdin must be valid UTF-8")
        self.assertEqual(records[2]["line"], 3)
        self.assertEqual(records[3]["input"], "orkun")

    def test_invalid_single_input_uses_stderr_and_exit_one(self):
        secret = "秘密値"
        result = run_cli(secret, "--json", "--no-model")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("error:", result.stderr)
        self.assertNotIn(secret, result.stderr)
        usage = run_cli("bat", secret, "--no-model")
        self.assertEqual(usage.returncode, 2)
        self.assertNotIn(secret, usage.stderr)

    def test_sqlite_register_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = str(Path(tmp) / "personal.sqlite")
            registered = run_cli(
                "register", "pp", "ភ្នំពេញ", "--dictionary", database, "--json",
            )
            self.assertEqual(registered.returncode, 0, registered.stderr)
            self.assertEqual(json.loads(registered.stdout), {"roman": "pp", "khmer": "ភ្នំពេញ"})

            converted = run_cli(
                "pp", "--mode", "place", "--dictionary", database, "--json", "--no-model",
            )
            self.assertEqual(converted.returncode, 0, converted.stderr)
            payload = json.loads(converted.stdout)
            self.assertEqual(payload["candidates"][0]["text"], "ភ្នំពេញ")
            self.assertIn("user_dictionary", payload["candidates"][0]["sources"])

    def test_registration_needs_file_and_handles_database_errors(self):
        result = run_cli("register", "pp", "ភ្នំពេញ", "--dictionary", ":memory:")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        with tempfile.TemporaryDirectory() as tmp:
            result = run_cli("bat", "--dictionary", tmp, "--json")
            self.assertEqual(result.returncode, 1)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
