"""Copy fidelity and output alphabet checks for the 0.1.3 release."""
import re
import unittest
from unittest.mock import Mock

import samdei_translit as st
from samdei_translit.model_provider import LocalSamdeiProvider
from samdei_translit.normalization import matches_input, valid_candidate


def forms(result):
    return [r["text"] for r in result["candidates"]]


class CopyGuard(unittest.TestCase):
    def test_independent_whole_dictionary_scan(self):
        e = st.Transliterator()
        self.assertEqual(len(e.dictionary), 133)
        for query in e.dictionary:
            rows = e.candidates(query, max_candidates=20)["candidates"]
            self.assertTrue(rows, query)
            for item in rows:
                output = item["text"]
                self.assertIsNone(re.search(r"\d", output), (query, output))
                for word in re.findall("[a-zA-Z]+", output):
                    self.assertIn(word.lower(), query.split(), (query, output))

    def test_reported_examples(self):
        for q, bad in [("krohom", "ក្រhom"), ("te", "ទេg"), ("khnom", "ខ្ញុំg"),
                       ("chong", "ចង់g"), ("mean", "មាន2"), ("mean", "មានg"),
                       ("siem reap", "សiem រៀប"), ("nh", "ខ្ញុំ2")]:
            self.assertFalse(matches_input(q, bad))
            self.assertNotIn(bad, forms(st.candidates(q, max_candidates=20)))

    def test_complete_words_and_occurrences(self):
        self.assertTrue(matches_input("ot mean wifi te", "អត់មាន WiFi ទេ"))
        self.assertTrue(matches_input("sok abc123", "សុខ abc123"))
        for bad in ("សុខ wi", "សុខ wifi wifi", "សុខ wife", "សុខ wífi", "សុខ wifi2"):
            self.assertFalse(matches_input("sok wifi", bad))
        for mode in ("auto", "text", "name", "place"):
            r = st.candidates("ot mean wifi te", mode=mode, max_candidates=20)
            self.assertIn("អត់មាន wifi ទេ", forms(r))
        self.assertTrue(any("wilson" in t.lower() for t in forms(
            st.candidates("Dara Wilson", mode="name", max_candidates=20))))

    def test_numbers_are_sequences(self):
        for source, output in [("nh 12", "ខ្ញុំ១២"), ("nh ១២", "ខ្ញុំ12"), ("nh 5,000", "ខ្ញុំ៥០០០"),
                               ("nh 5000.25", "ខ្ញុំ៥,០០០.២៥"), ("nh 12 12", "ខ្ញុំ12 ១២"),
                               ("nh 12 3", "ខ្ញុំ១២ 3"), ("nh 007", "ខ្ញុំ០០៧")]:
            self.assertTrue(matches_input(source, output), (source, output))
        for source, output in [("nh", "ខ្ញុំ១"), ("nh 12", "ខ្ញុំ"), ("nh 12", "ខ្ញុំ13"),
                               ("nh 12", "ខ្ញុំ១៣"), ("nh 12", "ខ្ញុំ12 12"), ("nh 12", "ខ្ញុំ1 ២"),
                               ("nh 1 2", "ខ្ញុំ១២"), ("nh 1 2", "ខ្ញុំ2 1"), ("nh 12 12", "ខ្ញុំ12"),
                               ("nh 1,50", "ខ្ញុំ150"), ("nh 1.50", "ខ្ញុំ1,50"), ("nh 007", "ខ្ញុំ7"),
                               ("nh 1.50", "ខ្ញុំ1 50"), ("nh 12 3", "ខ្ញុំ1 23")]:
            self.assertFalse(matches_input(source, output), (source, output))

    def test_real_numbers_with_and_without_inference(self):
        for e in (st.Transliterator(), st.Transliterator(model=False)):
            for q in ("nh ១២", "nh 12 12", "nh 1 2", "nh 5,000", "bat 12.50 riel", "nh 007"):
                rows = forms(e.candidates(q, max_candidates=20))
                self.assertTrue(rows, q)
                self.assertTrue(all(matches_input(q, s) for s in rows), (q, rows))

    def test_chat_suffix_only(self):
        self.assertTrue(matches_input("chren2", "ច្រើនៗ"))
        self.assertTrue(matches_input("chren2 2", "ច្រើនៗ២"))
        self.assertTrue(matches_input("chren2", "ច្រើន២"))
        self.assertFalse(matches_input("chren2", "ច្រើន"))
        for q in ("chren 2", "chren12", "chren2 2", "chren2.50", "chren22"):
            self.assertFalse(matches_input(q, "ច្រើនៗ"))
        self.assertIn("ច្រើនៗ", forms(st.candidates("chren2")))
        self.assertNotIn("ច្រើនៗ", forms(st.candidates("chren 2")))

    def test_explicit_alias_exception_is_local(self):
        e = st.Transliterator(registry=lambda: [("registered_person", "dara12", "តារា")])
        e.register("r12", "បន្ទប់")
        self.assertEqual(forms(e.candidates("r12"))[0], "បន្ទប់")
        self.assertEqual(forms(e.candidates("dara12", mode="name"))[0], "តារា")
        self.assertNotIn("តារា", forms(e.candidates("dara13", mode="name")))
        results = e.candidates("r12 bat 100 riel", max_candidates=20)["candidates"]
        self.assertIn("user_dictionary", results[0]["sources"])
        for c in results:
            if "user_dictionary" in c["sources"]:
                self.assertTrue(matches_input("bat 100 riel", c["text"]))

    def test_unicode_and_emoji(self):
        for tail in ("🌏", "☀", "😀", "가", "日本", "ก", "٣", "Ⅳ", "\u202e", "\u200d", "\ufe0f"):
            self.assertFalse(valid_candidate("ក" + tail))
            self.assertFalse(matches_input("ka", "ក" + tail))
        for output in ("ច្រើនៗ", "សុខ។", "ក\u17ca\u200c\u17b7", "ខ្ញុំ wifi?", "ក៖"):
            self.assertTrue(valid_candidate(output))
        self.assertTrue(forms(st.candidates("nh 😀"))[0].endswith(" 😀"))

    def test_piece_cannot_borrow_from_another(self):
        # Provider boundary only. Other tests execute the real ONNX graphs.
        provider = LocalSamdeiProvider()
        provider._decoder = Mock(max_words=8)
        provider._decoder.nbest.side_effect = [[("ខ្ញុំ wifi", 0)], [("ទៅ", 0)]]
        rows, status = provider.generate("nh! wifi tov")
        self.assertEqual(rows, [])
        self.assertEqual(status["status"], "no_candidates")

    def test_unknown_provider_output_rechecked(self):
        provider = Mock()
        provider.generate.return_value = ([{"text": t, "sources": ["samdei_model"]}
                                           for t in ["កg", "ក១", "ក😀", "កxyz", "កទេ2"]],
                                          {"available": True, "used": True, "status": "used"})
        result = st.Transliterator(model=provider).candidates("zzzz")
        self.assertEqual(result["candidates"], [])
        self.assertFalse(result["model_status"]["used"])
