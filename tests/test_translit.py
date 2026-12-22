"""Run against the installed wheel from any directory with unittest discover."""
import concurrent.futures
import importlib.metadata
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import samdei_translit as st
from samdei_translit._mini.utn61 import is_valid
from samdei_translit.model_provider import LocalSamdeiProvider, combine, ASSETS
from samdei_translit.normalization import canonical_candidate_key
from samdei_translit.phonetics import match_cost, weighted_distance


def texts(result):
    return [c["text"] for c in result["candidates"]]


class TestPublicAPI(unittest.TestCase):
    def setUp(self):
        self.engine = st.Transliterator()

    def test_metadata(self):
        self.assertEqual(st.__version__, "0.1.5")
        self.assertEqual(importlib.metadata.version("samdei-translit"), st.__version__)
        requirements = importlib.metadata.requires("samdei-translit")
        self.assertFalse(any(s.startswith(("samdei-type", "torch")) for s in requirements))

    def test_live_onnx(self):
        for query, expected in (("nh yut bontic", "ខ្ញុំយឺតបន្តិច"),
                                ("knhom jong tov phsar", "ខ្ញុំចង់ទៅផ្សារ"),
                                ("jam knhom bontech", "ចាំខ្ញុំបន្តិច"),
                                ("bong nham bay nov?", "បងញ៉ាំបាយនៅ?")):
            result = st.candidates(query, mode="text")
            self.assertEqual(result["model_status"]["status"], "used", result)
            self.assertEqual(texts(result)[0], expected)
            self.assertIn("samdei_model", result["candidates"][0]["sources"])
            self.assertNotIn("reasons", result["candidates"][0])

    def test_public_mini_reference(self):
        # Unmodified Type 1.0.2, Mini v4.0, int8 CPU, after WordLM reranking.
        expected = ["បាត់", "បាទ", "បាត", "បទ", "បាច់"]
        result = self.engine.candidates("bat", mode="text", explain=True)
        self.assertEqual(texts(result), expected)
        self.assertEqual(set(result["candidates"][0]["sources"]), {"samdei_model", "dictionary", "syllable_rule"})
        self.assertTrue(result["candidates"][0]["reasons"])
        raw = self.engine.model._decoder.nbest("bat")
        self.assertEqual([s for s, _ in raw], expected)
        for (_, score), ref in zip(raw, [-5.16914, -6.26888, -6.48131, -6.86498, -10.58125]):
            self.assertAlmostEqual(score, ref, delta=.1)

    def test_real_long_message(self):
        result = self.engine.candidates("knhom jong tov phsar nov phnom penh bong nham bay", mode="text")
        self.assertEqual(result["model_status"]["piece_count"], 2)
        self.assertEqual(texts(result)[0], "ខ្ញុំចង់ទៅផ្សារនៅភ្នំពេញបង ញ៉ាំបាយ")
        for candidate in result["candidates"]:
            if "samdei_model" in candidate["sources"]:
                self.assertIn("ផ្សារ", candidate["text"])
                self.assertIn("ញ៉ាំ", candidate["text"])

    def test_combination_uses_scores_and_full_coverage(self):
        options = [[("ខ្ញុំ", 0), ("ខ្ញុម", -10)], [("ទៅ", -1), ("ទោ", -2)]]
        self.assertEqual(combine(options), ["ខ្ញុំ ទៅ", "ខ្ញុំ ទោ", "ខ្ញុម ទៅ", "ខ្ញុម ទោ"])
        self.assertEqual(combine([options[0], [], options[1]]), [])
        self.assertLessEqual(len(combine([options[0]] * 24)), 32)

    def test_stable_pagination(self):
        full = self.engine.candidates("Chan Sophea", mode="name", max_candidates=20, explain=True)
        self.assertEqual(len(full["candidates"]), 20)
        for maximum in (1, 3, 5, 10, 19):
            raw = "  ＣＨＡＮ   Sôphea "
            small = self.engine.candidates(raw, "name", maximum, True)
            self.assertEqual(small["input"], raw)
            self.assertEqual(small["candidates"], full["candidates"][:maximum])
            self.assertTrue(small["has_more"])
        keys = [canonical_candidate_key(s) for s in texts(full)]
        self.assertEqual(len(keys), len(set(keys)))
        for rank, row in enumerate(full["candidates"], 1):
            self.assertEqual(row["rank"], rank)
            self.assertTrue(is_valid(row["text"]))

    def test_registry(self):
        entries = [("registered_person", "Dara", "ដារ៉ា"), ("registered_place", "Dara", "តារា")]
        engine = st.Transliterator(registry=lambda: entries)
        self.assertEqual(texts(engine.candidates("dara", "name"))[0], "ដារ៉ា")
        self.assertEqual(texts(engine.candidates("dara", "place"))[0], "តារា")
        self.assertIn("registered_person", engine.candidates("dara", "auto")["candidates"][0]["sources"]
                      + engine.candidates("dara", "auto")["candidates"][1]["sources"])
        entries.append(("registered_person", "Dara", "ដារ៉ា"))
        once = engine.candidates("dara", "name")
        entries.pop()
        self.assertEqual(once, engine.candidates("dara", "name"))
        engine.registry = lambda: self.fail("text mode used the registry")
        engine.candidates("Dara", "text")

    def test_registration(self):
        mapping = {"Chan Sophea": ["ចាន់ សុភា", "ច័ន្ទ សោភា"], "chan": "ចន"}
        self.assertEqual(self.engine.register_many(mapping), 3)
        self.assertEqual(self.engine.register_many(mapping), 0)
        result = self.engine.candidates("chan sophea", "name")
        self.assertEqual(set(texts(result)[:2]), set(mapping["Chan Sophea"]))
        self.assertTrue(all("user_dictionary" in r["sources"] for r in result["candidates"][:2]))
        self.engine.register("sophea", "សោភា")
        top = self.engine.candidates("sophea tov phsar", "text")["candidates"][0]
        self.assertEqual(top["text"], "សោភាទៅផ្សារ")
        self.assertTrue({"user_dictionary", "samdei_model"}.issubset(top["sources"]))

    def test_persistence_new_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "words.sqlite"
            engine = st.Transliterator(dictionary_path=db)
            engine.register("Abc", "កែវ")
            engine.register("ABC", "កែវ")
            query = "import sys, samdei_translit as st; print(st.Transliterator(sys.argv[1]).candidates('abc')['candidates'][0]['text'])"
            result = subprocess.check_output([sys.executable, "-I", "-X", "utf8", "-c", query, str(db)])
            self.assertEqual(result.decode().strip(), "កែវ")
            self.assertEqual(engine.user_dictionary.entries(), [("abc", "កែវ")])

    def test_atomic_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            for location in (None, Path(tmp) / "test.db"):
                engine = st.Transliterator(location)
                with self.assertRaises(ValueError):
                    engine.register_many({"abc": "កែវ", "xyz": "្ក"})
                self.assertEqual(engine.user_dictionary.entries(), [])
                with self.assertRaises(ValueError):
                    engine.register("a b c d e", "កែវ")

    def test_with_model_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = st.Transliterator(model=LocalSamdeiProvider(Path(tmp)))
            result = engine.candidates("nh yut bontic")
            self.assertEqual(result["model_status"]["status"], "unavailable")
            self.assertEqual(texts(result)[0], "ខ្ញុំយឺតបន្តិច")
            engine.register("xqz", "ភ្នំពេញ")
            self.assertEqual(texts(engine.candidates("xqz"))[0], "ភ្នំពេញ")
            self.assertGreater(len(texts(engine.candidates("kreun"))), 1)

    def test_rules_and_chart(self):
        engine = st.Transliterator(model=False)
        for roman, forms in {"k":["ក"], "kh":["ខ"], "nh":["ញ"], "th":["ឋ","ថ"], "n":["ណ","ន"],
                             "v":["វ"], "w":["វ"], "kei":["កី","កៃ"], "key":["កី","កៃ"],
                             "kar":["កា"], "kea":["កា"], "ko":["កុ","កូ"], "ku":["កុ","កូ"],
                             "kom":["កំ","កុំ"], "kum":["កំ","កុំ"], "ru":["ឫ","ឬ"],
                             "u":["ឧ","ឩ"], "kreun":["ក្រឺន","ក្រឹន"]}.items():
            result = engine.candidates(roman, max_candidates=20)
            self.assertTrue(set(forms).issubset(texts(result)), roman)
        self.assertTrue(all("syllable_rule" in c["sources"] for c in engine.candidates("kreun")["candidates"]))
        self.assertEqual(engine.candidates("zzzz")["candidates"], [])
        self.assertFalse(engine.candidates("zzzz")["has_more"])
        self.assertEqual(engine.candidates("bat")["model_status"]["status"], "disabled")

    def test_phonetic(self):
        self.assertAlmostEqual(weighted_distance("sophea", "sohpea"), .7)
        self.assertIsNone(match_cost("nh", "ng"))
        engine = st.Transliterator(model=False)
        self.assertIn("phonetic", engine.candidates("sohpea")["candidates"][0]["sources"])

    def test_repetition(self):
        for q in ("chren chren", "jren2"):
            result = self.engine.candidates(q, mode="text")
            self.assertIn("ច្រើនៗ", texts(result))

    def test_bounds(self):
        for value in ("", "  ", 3, [], None, "ខ្មែរ", "1", "a"*161, "ka "*25, "a"*41, "\x00x"):
            with self.assertRaises(st.TransliterationInputError):
                self.engine.candidates(value)
        for kwargs in ({"mode":"other"}, {"mode":[]}, {"explain":1}, {"max_candidates":0},
                       {"max_candidates":21}, {"max_candidates":True}, {"max_candidates":"1"}):
            with self.assertRaises(st.TransliterationInputError):
                self.engine.candidates("bat", **kwargs)

    def test_threaded(self):
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            outputs = list(pool.map(self.engine.candidates, ["bat"] * 8))
        self.assertTrue(all(out == outputs[0] for out in outputs))
