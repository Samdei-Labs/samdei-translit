import unittest
import regex
import samdei_translit as st


class Emoji(unittest.TestCase):
    def test_messages(self):
        for q, expected in [("orkun 😊", "អរគុណ 😊"), ("nh yut bontic🥹", "ខ្ញុំយឺតបន្តិច🥹"),
                            ("📍Phnom Penh 🇰🇭", "📍ភ្នំពេញ 🇰🇭"),
                            ("👍🏽nh❤️bat👨‍👩‍👧‍👦", "👍🏽ខ្ញុំ❤️បាត់👨‍👩‍👧‍👦")]:
            r = st.candidates(q)
            self.assertEqual(r["input"], q)
            self.assertEqual(r["candidates"][0]["text"], expected)
            self.assertTrue(r["model_status"]["used"])

    def test_all_modes_and_limits(self):
        q = "👋🏽Chan Sophea🇰🇭🇰🇭bat❤️1️⃣"
        for mode in ("auto", "name", "place", "text"):
            r = st.candidates(q, mode, 20, True)
            rows = r["candidates"]
            self.assertEqual(r["model_status"]["piece_count"], 2)
            self.assertEqual(len(rows), 20)
            self.assertEqual(len({c["text"] for c in rows}), 20)
            self.assertTrue(r["has_more"])
            self.assertEqual(st.candidates(q, mode, 2, True)["candidates"], rows[:2])
            for c in rows:
                self.assertEqual([x for x in regex.findall(r"\X", c["text"])
                                  if regex.search(r"\p{Extended_Pictographic}|\p{Regional_Indicator}|\u20e3", x)],
                                 ["👋🏽", "🇰🇭", "🇰🇭", "❤️", "1️⃣"])
                self.assertIn("literal", c["sources"])
                self.assertEqual([x["source"] for x in c["reasons"]], c["sources"])

    def test_literal_only(self):
        for q in ("1️⃣#️⃣*️⃣", "👨‍👩‍👧‍👦🏳️‍🌈", "🇰🇭🇰🇭", "12😊 ៣!", "👍🏽", "❤️‍🔥", "🎉"*24):
            r = st.candidates(q)
            self.assertEqual([c["text"] for c in r["candidates"]], [q])
            self.assertEqual(r["model_status"]["status"], "not_needed")
            self.assertFalse(r["model_status"]["used"])

    def test_digits_and_dictionary(self):
        e = st.Transliterator(model=False)
        e.register("pp", "ភ្នំពេញ")
        r = e.candidates("pp 12😊bat ៣")
        self.assertEqual(r["model_status"]["status"], "disabled")
        self.assertEqual(r["candidates"][0]["text"], "ភ្នំពេញ១២😊បាត់៣")
        self.assertFalse(e.candidates("pp😊zzzzz")["candidates"])
        self.assertFalse(e.candidates("zzzzz😊pp")["candidates"])
        with self.assertRaises(st.TransliterationInputError):
            e.register("pp😊", "ភ្នំពេញ")

    def test_invalid(self):
        for q in ["😊"*25, "nh "+ "👨‍👩‍👧‍👦"*23, "nh 😊\u202eABC", "nh 😊\u200d", "nh 🇰",
                  "nh 🏽", "nh \u200d", "nh\u2066😊", "nh \ufe0f", "nh 😊\x00",
                  "nh 😊x\ufe0f\u20e3", "nh 😊"+ "9"*41, "😊 "+"a "*24, "nh 😊한국"]:
            with self.assertRaises(st.TransliterationInputError, msg=ascii(q)):
                st.candidates(q)
