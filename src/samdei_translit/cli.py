"""Command-line wrapper around the public Samdei Translit API."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from typing import Any

from . import __version__
from .normalization import MAX_INPUT_CHARS, TransliterationInputError
from .service import DEFAULT_CANDIDATES, MAX_CANDIDATES, MODES, Transliterator


EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2


class _ArgumentParser(argparse.ArgumentParser):
    """Avoid echoing arbitrary user arguments in usage diagnostics."""

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        if message.startswith("unrecognized arguments:"):
            message = "unrecognized arguments (quote the input as one argument)"
        elif "invalid choice:" in message:
            message = "--mode must be auto, text, name, or place"
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def _candidate_limit(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be an integer from 1 to {MAX_CANDIDATES}") from exc
    if not 1 <= number <= MAX_CANDIDATES:
        raise argparse.ArgumentTypeError(f"must be an integer from 1 to {MAX_CANDIDATES}")
    return number


def _conversion_parser() -> _ArgumentParser:
    parser = _ArgumentParser(
        prog="samdei-translit", allow_abbrev=False,
        description="Generate ranked Khmer spellings from Romanized Khmer.",
        epilog=(
            "Use '-' as TEXT to read one input per line and write JSON Lines. "
            "Use 'samdei-translit register --help' to add a SQLite dictionary entry."
        ),
    )
    parser.add_argument("text", help="Romanized Khmer input, or '-' for line-oriented stdin")
    parser.add_argument(
        "--mode", choices=MODES, default="auto",
        help="ranking mode (default: auto)",
    )
    parser.add_argument(
        "--max-candidates", type=_candidate_limit, default=DEFAULT_CANDIDATES, metavar="N",
        help="return 1 to 20 candidates (default: 5)",
    )
    parser.add_argument("--explain", action="store_true", help="include supporting evidence")
    parser.add_argument("--json", action="store_true", help="write one UTF-8 JSON result")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--dictionary", metavar="FILE",
        help="use the explicitly selected SQLite personal dictionary",
    )
    parser.add_argument(
        "--no-model", action="store_true",
        help="disable bundled model inference",
    )
    return parser


def _register_parser() -> _ArgumentParser:
    parser = _ArgumentParser(
        prog="samdei-translit register", allow_abbrev=False,
        description="Add one Roman-to-Khmer spelling to a SQLite personal dictionary.",
    )
    parser.add_argument("roman", help="Romanized key")
    parser.add_argument("khmer", help="Khmer spelling")
    parser.add_argument(
        "--dictionary", required=True, metavar="FILE",
        help="SQLite personal dictionary to update",
    )
    parser.add_argument("--json", action="store_true", help="write the registered pair as UTF-8 JSON")
    return parser


def _configure_stdio() -> None:
    """Use deterministic UTF-8 for Khmer text even under a non-UTF-8 locale."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="strict")


def _json_line(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, separators=(",", ":")), flush=True)


def _print_human(result: dict[str, Any], *, explain: bool) -> None:
    candidates = result["candidates"]
    if not candidates:
        print("No candidates.")
    for item in candidates:
        print(f"{item['rank']}. {item['text']}")
        if explain:
            print(f"   sources: {', '.join(item['sources'])}")
            for reason in item.get("reasons", ()):
                details = "; ".join(reason["details"])
                print(f"   {reason['source']}: {details}")

    status = result["model_status"]["status"]
    if status not in ("used", "partial", "not_needed"):
        print(f"Model: {status}")
    elif not result["model_status"]["configured"]:
        print("Model: disabled (not needed for this input)")


def _error(message: str) -> int:
    print(f"samdei-translit: error: {message}", file=sys.stderr)
    return EXIT_ERROR


def _batch_error(line_number: int, message: str, error_type: str = "invalid_input") -> None:
    _json_line({"line": line_number, "error": {"type": error_type, "message": message}})
    print(f"samdei-translit: line {line_number}: {message}", file=sys.stderr, flush=True)


def _convert_batch(engine: Transliterator, args: argparse.Namespace) -> int:
    failed = False
    line_number = 0
    # A UTF-8 character takes at most four bytes, plus CRLF. Read bounded
    # chunks so an arbitrarily long invalid line never accumulates in memory.
    limit = MAX_INPUT_CHARS * 4 + 2
    stream = sys.stdin.buffer
    try:
        while True:
            raw = stream.readline(limit + 1)
            if not raw:
                break
            line_number += 1
            if len(raw) > limit:
                while raw and not raw.endswith(b"\n"):
                    raw = stream.readline(limit + 1)
                failed = True
                _batch_error(line_number, f"'text' must be at most {MAX_INPUT_CHARS} characters")
                continue
            if raw.endswith(b"\n"):
                raw = raw[:-1].removesuffix(b"\r")
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                failed = True
                _batch_error(line_number, "stdin must be valid UTF-8")
                continue
            try:
                result = engine.candidates(
                    text,
                    mode=args.mode,
                    max_candidates=args.max_candidates,
                    explain=args.explain,
                )
            except TransliterationInputError as exc:
                failed = True
                _batch_error(line_number, str(exc))
                continue
            except (OSError, sqlite3.Error):
                failed = True
                _batch_error(line_number, "could not access the conversion data or dictionary", "conversion_error")
                continue
            _json_line(result)
    except BrokenPipeError:
        raise
    except OSError:
        return _error("could not read stdin or write stdout")
    return EXIT_ERROR if failed else EXIT_OK


def _convert(argv: Sequence[str]) -> int:
    args = _conversion_parser().parse_args(argv)
    try:
        engine = Transliterator(dictionary_path=args.dictionary, model=False if args.no_model else None)
    except TransliterationInputError as exc:
        return _error(str(exc))
    except (OSError, sqlite3.Error):
        return _error("could not access the conversion data or dictionary")

    if args.text == "-":
        return _convert_batch(engine, args)

    try:
        result = engine.candidates(
            args.text,
            mode=args.mode,
            max_candidates=args.max_candidates,
            explain=args.explain,
        )
    except TransliterationInputError as exc:
        return _error(str(exc))
    except (OSError, sqlite3.Error):
        return _error("could not access the conversion data or dictionary")

    if args.json:
        _json_line(result)
    else:
        _print_human(result, explain=args.explain)
    return EXIT_OK


def _register(argv: Sequence[str]) -> int:
    args = _register_parser().parse_args(argv)
    if args.dictionary == ":memory:":
        return _error("registration requires a persistent SQLite dictionary file")
    try:
        pair = Transliterator(dictionary_path=args.dictionary, model=False).register(args.roman, args.khmer)
    except TransliterationInputError as exc:
        return _error(str(exc))
    except (OSError, sqlite3.Error):
        return _error("could not access the conversion data or dictionary")

    if args.json:
        _json_line(pair)
    else:
        print(f"Registered: {pair['roman']} → {pair['khmer']}")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run the console command and return its documented process status."""
    _configure_stdio()
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        if arguments[:1] == ["register"]:
            return _register(arguments[1:])
        return _convert(arguments)
    except BrokenPipeError:
        # A downstream reader may close a pipeline early. Silence the final
        # stdout flush as well, which would otherwise print another exception.
        import os

        with open(os.devnull, "wb") as null:
            os.dup2(null.fileno(), sys.stdout.fileno())
        return EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover - the package entry point covers this path
    raise SystemExit(main())
