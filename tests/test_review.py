"""Public API regressions identified during the 0.1.1 pre-release review."""
import concurrent.futures
import itertools
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import samdei_translit as st
from samdei_translit.model_provider import ASSETS, LocalSamdeiProvider, combine
from samdei_translit.normalization import canonical_candidate_key, valid_candidate


def top(result):
    return result["candidates"][0]


class Review(unittest.TestCase):
    def test_unicode_boundaries(self):
        bad = ["ក\u202eABC", "ក\u2066ខ", "ក\u202c", "ក\u200e", "ក\u200f", "ក\u2060", "ក\u200d",
               "ក\u200c", "ក\ufeff", "ក\u00ad", "ក\u061c", "ក\x00", "ក\n", "ក\u2028"]
        for value in bad:
            self.assertFalse(valid_candidate(value), ascii(value))
        self.assertTrue(valid_candidate("អត់មាន wifi ទេ"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "user.db"
            engine = st.Transliterator(path, model=False, registry=lambda: [
                ("registered_person", "abc", v) for v in bad])
            for value in bad:
                with self.assertRaises(st.TransliterationInputError, msg=ascii(value)):
                    engine.register("abc", value)
            # Simulate a database edited outside the library.
            conn = sqlite3.connect(path)
            with conn:
                conn.executemany("INSERT INTO samdei_user_words VALUES (?,?)", [("abc", v) for v in bad])
            conn.close()
            self.assertEqual(engine.user_dictionary.entries(), [])
            self.assertFalse(any({"registered_person", "user_dictionary"} & set(c["sources"])
                                 for c in engine.candidates("abc", mode="name")["candidates"]))
            for spelling in ("ក\u17ca\u200c\u17b7", "ប\u17c9\u200c\u17b7", "ក\u17dd"):
                self.assertTrue(valid_candidate(spelling))
                self.assertEqual(engine.register("valid", spelling)["khmer"], spelling)
            self.assertEqual(len(engine.user_dictionary.entries()), 3)

    def test_mixed_latin_model_output(self):
        result = st.candidates("ot mean wifi te", mode="text")
        self.assertEqual(top(result)["text"], "អត់មាន wifi ទេ")
        self.assertIn("samdei_model", top(result)["sources"])

    def test_corrupt_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "model"
            shutil.copytree(ASSETS, folder)
            file = folder / "onnx" / "decoder_step.int8.onnx"
            with file.open("r+b") as stream:
                byte = stream.read(1)[0]
                stream.seek(0)
                stream.write(bytes([byte ^ 1]))
            with patch("samdei_translit._mini.decoder.Decoder") as decoder:
                result = st.Transliterator(model=LocalSamdeiProvider(folder)).candidates("nh yut bontic")
                decoder.assert_not_called()
            self.assertEqual(result["model_status"]["detail"], "AssetIntegrityError")
            self.assertFalse(result["model_status"]["used"])
            self.assertEqual(top(result)["text"], "ខ្ញុំយឺតបន្តិច")

    def test_cannot_score_failed_piece(self):
        self.assertFalse(combine([[("ទៅ", 0)], [("xyz", float("-inf"))]]))
        self.assertEqual(combine([[("សុខ", float("nan")), ("សុក", -1)]]), ["សុក"])

    def test_relative_db_path(self):
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                db = "words #1?.sqlite"
                e = st.Transliterator(db, model=False)
                e.register("sok", "សុខ")
                Path("sub").mkdir()
                os.chdir("sub")
                e.register("abc", "កែវ")
                self.assertEqual(len(e.user_dictionary.entries()), 2)
                self.assertFalse(Path(db).exists())
                self.assertEqual(top(e.candidates("abc"))["text"], "កែវ")
            finally:
                os.chdir(original)

    def test_concurrent_sqlite(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "words.db"
            def write(i):
                engine = st.Transliterator(db, model=False)
                return engine.register_many({f"key{i}": "សុខ", "sok": "សុខ"})
            with concurrent.futures.ThreadPoolExecutor(6) as pool:
                self.assertEqual(sum(pool.map(write, range(30))), 31)
            e = st.Transliterator(db, model=False)
            self.assertEqual(len(e.user_dictionary.entries()), 31)
            self.assertEqual(top(e.candidates("key23"))["text"], "សុខ")
            with sqlite3.connect(db) as conn:
                self.assertEqual(conn.execute("PRAGMA quick_check").fetchone()[0], "ok")
            conn.close()

    def test_capacity_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            for path in (None, Path(tmp) / "user.db"):
                e = st.Transliterator(path, model=False)
                self.assertEqual(e.register_many({f"k{i}": "សុខ" for i in range(1999)}), 1999)
                with self.assertRaises(st.TransliterationInputError):
                    e.register_many({"abc": "សុខ", "def": "សុខ"})
                self.assertEqual(len(e.user_dictionary.entries()), 1999)
                with self.assertRaises(st.TransliterationInputError):
                    e.register_many({"k1": ["សុខ"] * 2001})

    def test_invalid_spelling_never_returned(self):
        for value in ["សុខ fake@example.invalid", "សុខ 01234", "សុខ!", "សុខ,សុខ", "ក្"]:
            e = st.Transliterator(model=False, registry=lambda: [("registered_person", "sok", value)])
            with self.assertRaises(st.TransliterationInputError):
                e.register("sok", value)
            self.assertTrue(all("registered_person" not in c["sources"]
                                for c in e.candidates("sok", mode="name")["candidates"]))

    def test_registry_bounds_and_short_keys(self):
        for rows in (itertools.repeat(("registered_person", "abc", "សុខ")), [("person", "sok")]):
            e = st.Transliterator(registry=lambda: rows, model=False)
            with self.assertRaises(st.TransliterationInputError):
                e.candidates("sok", mode="name")
        e = st.Transliterator(registry=lambda: [("registered_person", "ng", "សុខ")], model=False)
        self.assertNotIn("សុខ", [c["text"] for c in e.candidates("nh", mode="name")["candidates"]])
        for kwargs in ({"model": 1}, {"dictionary_path": ""}, {"registry": []}):
            with self.assertRaises(st.TransliterationInputError):
                st.Transliterator(**kwargs)

    def test_complete_fallback(self):
        e = st.Transliterator(model=False)
        self.assertIn("៥,០០០", top(e.candidates("bat 5,000 riel"))["text"])
        self.assertEqual(top(e.candidates("som sok sabbay"))["text"], "សុំសុខសប្បាយ")
        self.assertFalse(e.candidates("sok zzzzz sok")["candidates"])

    def test_gap_and_reasons(self):
        e = st.Transliterator()
        e.register("pp", "ភ្នំពេញ")
        result = e.candidates("pp, knhom min deng te", explain=True)
        self.assertTrue(result["model_status"]["partial_used"])
        item = top(result)
        self.assertEqual(item["text"], "ភ្នំពេញ ខ្ញុំមិនដឹងទេ")
        reasons = {r["source"]: r for r in item["reasons"]}
        self.assertEqual(reasons["user_dictionary"]["covered_tokens"], 1)
        self.assertIn("model for unregistered span", reasons["samdei_model"]["details"])
        self.assertEqual(len(reasons), len(item["sources"]))
        self.assertTrue(all(r["source_rank"] > 0 for r in item["reasons"]))

    def test_extremes_and_pagination(self):
        for q in ("aeiou "*24, "a"*40, "a "*23+"bat", "nh? "*12, "sok "*20+"bat"):
            r = st.candidates(q, max_candidates=20)
            rows = r["candidates"]
            self.assertEqual(len(rows), len({canonical_candidate_key(c["text"]) for c in rows}))
            self.assertEqual(rows[:3], st.candidates(q, max_candidates=3)["candidates"])
            self.assertEqual(r["input"], q)
            self.assertLessEqual(len(rows), 20)

    def test_existing_same_name_variants(self):
        e = st.Transliterator(model=False)
        e.register_many({"chan": ["ចាន់", "ច័ន្ទ", "ចាន"]})
        for mode in ("auto", "text", "name", "place"):
            rows = e.candidates(" CHAN ", mode, 3)["candidates"]
            self.assertEqual({c["text"] for c in rows}, {"ចាន់", "ច័ន្ទ", "ចាន"})
            self.assertTrue(all(c["sources"].count("user_dictionary") == 1 for c in rows))
