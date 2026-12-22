# Samdei Translit CLI guide

Version 0.1.6 adds a thin command-line wrapper around the same `Transliterator` API used by Python. Candidate generation, ranking, model use, dictionary rules, input limits, emoji handling, number checks and Khmer validation remain in the library.

## Convert one input

```sh
samdei-translit "Chan Sophea" --mode name --max-candidates 5
python -m samdei_translit "Chan Sophea" --mode name --max-candidates 5
```

Add `--explain` for sources and evidence. Add `--json` for one UTF-8 JSON object whose successful result has the same schema as `Transliterator.candidates(...)`.

```sh
samdei-translit "orkun 😊" --json
```

The modes are `auto`, `text`, `name` and `place`. Candidate limits are 1–20. The bundled model is enabled by default. `--no-model` disables it. The result reports `model_status.configured: false` and `status: "disabled"` for inputs requiring conversion (`not_needed` for literal-only emoji input).

Use `--` before a positional input that begins with a hyphen or equals the reserved `register` command. For example, `samdei-translit --json -- "-12.50😊"`.

## Stream JSON Lines

Use `-` as the input argument. Each UTF-8 input line is processed and emitted before the next line is read. Output is JSON Lines whether or not `--json` is present.

```sh
printf 'bat\nChan Sophea\norkun 😊\n' |
  samdei-translit - --mode auto --max-candidates 3 > results.jsonl
```

A successful line is the normal Python result object. An invalid line produces an error record such as:

```json
{"line":2,"error":{"type":"invalid_input","message":"'text' must not be empty"}}
```

Processing continues after invalid UTF-8, invalid text or an overlong line. Diagnostics go to stderr and identify only the line number and error. Input is bounded and handled one line at a time. Successful records include the original input, so store or redirect output appropriately if it contains personal information. The final exit status is 1 if any line failed.

## Personal SQLite dictionary

Only a dictionary explicitly selected with `--dictionary` is opened. Register one pair, then use the same file in later commands:

```sh
samdei-translit register "pp" "ភ្នំពេញ" --dictionary words.sqlite
samdei-translit "pp" --mode place --dictionary words.sqlite --json
```

Registration calls the existing `Transliterator.register` validation and is idempotent for repeated pairs. Use `--json` to receive the registered pair. The dictionary is a plain-text SQLite store, and a persistent file is required for registration.

## Exit status

- `0`: the request succeeded (a valid request may still have no candidates)
- `1`: invalid conversion input, a dictionary/storage error, or at least one failed stdin line
- `2`: command syntax, mode or candidate-limit error

Standard output contains results. Error diagnostics use standard error. Run `samdei-translit --help` or `samdei-translit register --help` for the complete usage text.
