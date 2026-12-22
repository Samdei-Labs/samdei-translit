# Samdei Translit

Developed by [Samdei Labs](https://samdei-labs.github.io/).

Get ranked Khmer spellings from Khmer written in Latin letters. Use the suggestions from the command line or a Python application, check the evidence for each spelling, or add a personal dictionary. For example, `bat` can be written as បាត់, បាទ or បាត.

## Install 0.1.6

Use Python 3.10+ in a virtual environment. Install [Samdei Translit from PyPI](https://pypi.org/project/samdei-translit/).

```sh
python -m pip install samdei-translit==0.1.6
```

pip installs NumPy, ONNX Runtime, regex and KhmerCut. The Mini model, vocabulary, word language model and dictionary are included. Conversion works offline with no separate Samdei Type installation or model download.

Tested on Apple Silicon macOS with CPython 3.13 and 3.14. The Python version requirement describes the source syntax. Other platforms and Python versions depend on compatible native packages and remain untested.

## Command line

Both commands use the same candidate generation and ranking as the Python API.

```sh
samdei-translit "Chan Sophea" --mode name --max-candidates 5
python -m samdei_translit "Chan Sophea" --mode name --explain
samdei-translit "orkun 😊" --json
```

The modes are `auto`, `text`, `name` and `place`. Add `--json` to receive the full Python result schema or `--explain` to include supporting evidence.

Use `-` for UTF-8 input from stdin, one line per request. The command emits one JSON Lines record per input line and continues after invalid lines.

```sh
printf 'bat\nChan Sophea\n' | samdei-translit - --max-candidates 3
```

Register a personal spelling and use the same SQLite dictionary later:

```sh
samdei-translit register "pp" "ភ្នំពេញ" --dictionary words.sqlite
samdei-translit "pp" --mode place --dictionary words.sqlite --json
```

Use `--no-model` to disable inference. Exit codes are 0 for success, 1 for an input or processing error, and 2 for incorrect command usage. See the [CLI guide](https://github.com/Samdei-Labs/samdei-translit/blob/v0.1.6/CLI_GUIDE.md) for examples, error records and the full CLI contract.

## Get suggestions

```python
import samdei_translit as st

result = st.candidates("bat", max_candidates=3)
print([item["text"] for item in result["candidates"]])
# ['បាត់', 'បាទ', 'បាត']

names = st.candidates("Chan Sophea", mode="name", max_candidates=2, explain=True)
for item in names["candidates"]:
    print(item["rank"], item["text"], item["sources"])
# 1 ចាន់ សុភា ['dictionary']
# 2 ចាន់ សោភា ['dictionary']
```

`candidates(text, mode="auto", max_candidates=5, explain=False)`

| Mode | Behavior |
| --- | --- |
| `auto` | General input and exact full matches in the optional registry |
| `text` | Messages, with no registry lookup |
| `name` | Favors registered people and checks close spellings |
| `place` | Favors registered places and checks close spellings |

The result contains the original `input`, `mode`, `candidates`, `has_more` and `model_status`. Choose 1–20 results. The limit applies after merging duplicates and ranking. An empty list means no complete suggestion was found.

Each item includes a one-based `rank`, `text`, `sources` and a `score` for comparing suggestions within the request. Scores are not probabilities. Set `explain=True` for `reasons` with supporting ranks, token counts and details.

## Add spellings

```python
import samdei_translit as st

engine = st.Transliterator(dictionary_path="words.sqlite")
engine.register("pp", "ភ្នំពេញ")
engine.register_many({"chan sophea": ["ចាន់ សុភា", "ច័ន្ទ សោភា"], "bt": "បាទ"})
print(engine.candidates("pp", mode="place")["candidates"][0]["text"])
# ភ្នំពេញ
```

Personal entries take priority in every mode. Reopen the same SQLite file to reuse them. It stores plain text. For an in-memory dictionary use `st.register` and `st.register_many` with `st.candidates`. Batch registration is atomic and returns the number of new pairs. Each dictionary and batch can hold up to 2,000 pairs. Keys allow 4 words and 40 characters, spellings up to 80 Khmer characters including spaces.

To keep people and places separate, pass a function that yields up to 2,000 authorized rows per lookup. Add rows for aliases.

```python
import samdei_translit as st

def registry():
    yield "registered_person", "Dara", "ដារ៉ា"
    yield "registered_place", "Wat Phnom", "វត្តភ្នំ"

engine = st.Transliterator(registry=registry)
print(engine.candidates("Dara", mode="name")["candidates"][0]["text"])  # ដារ៉ា
```

## Input and limits

- Use natural word boundaries. `nh yut bontic` gives ខ្ញុំយឺតបន្តិច in text mode. Joining the words can change the reading. Mini splits at punctuation or after eight words. Long messages can lose context. Check important names and amounts.
- Use up to 160 characters before and after normalization, 24 tokens including punctuation and emoji, and 40 characters per token. Syllable rules support words up to 24 letters. Invalid input raises `st.TransliterationInputError`.
- Emoji keep their positions. `orkun 😊` gives អរគុណ 😊. The model can retain complete Latin words from the input. Suggestions with invented fragments or inconsistent numbers are filtered.
- ASCII and Khmer digits are equivalent. Write signed numbers as in `bat -12.50 riel`. Ambiguous forms like `- 12` raise an error. A word ending in `2` can express repetition, as in `chren2` → ច្រើនៗ. Explicit registered aliases can replace unsigned digits within the alias.
- `model_status["status"]` reports `used`, `partial`, `disabled`, `not_needed`, `no_candidates`, `unavailable` or `error`. If model files are missing or damaged, dictionary and rule suggestions still work. Use `st.Transliterator(model=False)` to skip inference.

## Build and test from a checkout

```sh
python -m pip install build twine
python -m build
python -m pip install dist/samdei_translit-0.1.6-py3-none-any.whl
python -m unittest discover -s tests -v
python -m twine check --strict dist/*
```

## Sources and licensing

The project code and curated dictionary use Apache-2.0. The 133-key dictionary was selected from local Mini outputs for a new word list. It replaces the preview dictionary, so coverage and ranking can differ from 0.1.4.

Inference is adapted from [Samdei Type 1.0.2](https://pypi.org/project/samdei-type/1.0.2/). The [Mini v4.0 files](https://huggingface.co/samdei/samdei-type-mini/tree/26b97d4d30f8490926726cf1b70e821245a2655e) are Apache-2.0. The Khmer checks reference [Unicode Technical Note #61](https://www.unicode.org/notes/tn61/). SIL Global’s Khmer normalization code retains its MIT license.

The combined distribution uses the SPDX expression `Apache-2.0 AND MIT`. See [LICENSE](LICENSE), [LICENSE-SIL.txt](LICENSE-SIL.txt), [NOTICE](NOTICE) and the [model notice](src/samdei_translit/_mini/assets/NOTICE). Dependencies installed separately by pip retain their own licenses.
