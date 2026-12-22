"""Sign fidelity for all candidate sources, numeric literals and aliases."""
import re
import unittest
import samdei_translit as st
from samdei_translit.normalization import matches_input, normalize_roman


class SignedNumbers(unittest.TestCase):
    def test_model_and_rule_signs(self):
        for e in (st.Transliterator(), st.Transliterator(model=False)):
            for form, expected in [("-12.50", "-12.50"), ("+12.50", "+12.50"),
                                   ("−១២.៥០", "-12.50"), ("－１２.５０", "-12.50"),
                                   ("＋１２.５０", "+12.50"), ("-0.05", "-0.05"),
                                   ("-5,000.00", "-5000.00")]:
                q = f"bat {form} riel"
                rows = e.candidates(q, max_candidates=20)["candidates"]
                self.assertTrue(rows, q)
                for c in rows:
                    out = c["text"].translate(str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789"))
                    self.assertEqual(re.findall(r"[+-]?\d+(?:\.\d+)?", out.replace(",", "")), [expected])
                    self.assertTrue(matches_input(normalize_roman(q), c["text"]))

    def test_sign_change_or_detachment(self):
        q = "bat -12.50 riel"
        for bad in ("បាត់12.50", "បាត់+12.50", "បាត់- 12.50", "បាត់-12.50 -១២.៥០",
                    "បាត់", "បាត់-1250", "បាត់-12,50", "បាត់--12.50", "បាត់-12.5"):
            self.assertFalse(matches_input(q, bad), bad)
        self.assertFalse(matches_input("bat 12", "បាត់-12"))
        self.assertFalse(matches_input("bat 12", "បាត់+12"))
        self.assertFalse(matches_input("bat -12 +12", "បាត់+12 -12"))
        self.assertTrue(matches_input("bat -12 +12", "បាត់-១២ +12"))
        self.assertTrue(matches_input("chren2 -12", "ច្រើនៗ-១២"))
        self.assertFalse(matches_input("chren2 -12", "ច្រើនៗ១២"))

    def test_ambiguous_inputs(self):
        for q in ("bat - 12", "bat−12", "bat-12", "bat + 12", "bat --12", "bat +-12",
                  "bat -.5", "bat .5", "bat 12. 50", "bat 12 .50", "bat 5, 000",
                  "bat 1.2.3", "bat 1.234,56", "bat -12-13", "bat😊- 12"):
            with self.assertRaises(st.TransliterationInputError, msg=q):
                st.candidates(q)

    def test_alias_and_spans(self):
        e = st.Transliterator(registry=lambda: [("registered_place", "pp -12", "កំពត")])
        with self.assertRaises(st.TransliterationInputError):
            e.register("pp -12", "កំពត")
        e.register("pp", "ភ្នំពេញ")
        for q in ("pp -12", "pp -12😊bat +3", "nh yut bontic! bat -12.50 riel",
                  "nh yut bontic knhom jong tov phsar nov bat -12.50 riel"):
            rows = e.candidates(q, mode="place", max_candidates=20)["candidates"]
            self.assertTrue(rows, q)
            for item in rows:
                self.assertRegex(item["text"], r"-(?:12|១២)")
                if "😊" in q:
                    self.assertRegex(item["text"], r"😊.*\+[3៣]")
        self.assertEqual(st.candidates("-12.50😊")["candidates"][0]["text"], "-12.50😊")

    def test_published_examples(self):
        def forms(q, mode="auto"):
            return [r["text"] for r in st.candidates(q, mode=mode, max_candidates=3)["candidates"]]
        self.assertEqual(forms("bat"), ["បាត់", "បាទ", "បាត"])
        self.assertEqual(forms("Chan-Sophea", "name"), forms("Chan Sophea", "name"))
        self.assertEqual(forms("Chan Sophea", "name"), ["ចាន់ សុភា", "ចាន់ សោភា", "ច័ន្ទសភា"])
        self.assertIn("ច្រើនៗ", forms("chren2"))
        self.assertEqual(forms("orkun 😊")[0], "អរគុណ 😊")
