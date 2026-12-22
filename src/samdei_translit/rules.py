"""Bounded weighted onset/nucleus/coda transliteration for unlisted words."""

from functools import lru_cache
from typing import Dict, List, Tuple

# Both Khmer consonant registers and common chat spellings.
# Order is a heuristic preference.
ONSETS = {
    "k": ("ក", "គ"), "kh": ("ខ", "ឃ", "គ"), "g": ("គ", "ក"), "gh": ("ឃ",),
    "ng": ("ង",), "ch": ("ច", "ជ", "ឆ"), "chh": ("ឆ", "ឈ"),
    "j": ("ជ", "ច"), "jh": ("ឈ",), "nh": ("ញ",),
    "d": ("ដ", "ទ"), "dd": ("ឌ",), "ddh": ("ឍ",),
    "t": ("ត", "ទ"), "tt": ("ទ",), "th": ("ថ", "ធ", "ឋ"), "tth": ("ធ",),
    "n": ("ន", "ណ"), "b": ("ប",), "bh": ("ផ", "ភ"), "p": ("ព", "ប"),
    "ph": ("ផ", "ភ", "ព"), "m": ("ម",), "y": ("យ",), "r": ("រ",),
    "l": ("ល", "ឡ"), "v": ("វ",), "w": ("វ",), "s": ("ស",), "h": ("ហ",),
    "f": ("ហ្វ",), "c": ("ច", "ក"), "": ("អ",),
}
CLUSTERS = {
    "knh": ("ខ្ញ",), "khn": ("ខ្ន",), "khm": ("ខ្ម",),
    "khl": ("ខ្ល",), "khr": ("ខ្រ", "គ្រ"), "chr": ("ច្រ", "ជ្រ"),
    "chn": ("ច្ន", "ឆ្ន", "ជ្ន"), "phl": ("ភ្ល",), "phr": ("ព្រ", "ភ្រ"),
    "thn": ("ថ្ន", "ធ្ន"), "thm": ("ថ្ម",), "thl": ("ថ្ល", "ធ្ល"),
    "sng": ("ស្ង",), "kr": ("ក្រ", "គ្រ"), "kl": ("ក្ល", "ឃ្ល"),
    "kn": ("ក្ន",), "km": ("ក្ម",), "kv": ("ក្វ",),
    "pr": ("ប្រ", "ព្រ"), "pl": ("ប្ល", "ភ្ល"), "tr": ("ត្រ", "ទ្រ"),
    "sr": ("ស្រ",), "sl": ("ស្ល",), "sm": ("ស្ម",), "sn": ("ស្ន",),
    "sp": ("ស្ព", "ស្ប"), "st": ("ស្ត", "ស្ទ"), "sk": ("ស្ក",),
    "br": ("ប្រ",), "gr": ("គ្រ",), "jr": ("ជ្រ",), "ml": ("ម្ល",),
    "mr": ("ម្រ",), "ps": ("ផ្ស",), "pn": ("ផ្ន",), "phn": ("ភ្ន",),
    "tb": ("ត្ប",), "chv": ("ឆ្វ",), "chng": ("ឆ្ង",),
}
NUCLEI = {
    "a": ("ា", "", "័"), "ar": ("ា", "ារ"), "aa": ("ា",),
    "ea": ("ា", "ៀ", "ែ"), "e": ("េ", "ិ", "ែ", "ឹ", "ឺ"),
    "i": ("ិ", "ី", "ឹ"), "ei": ("ី", "ៃ", "េ"), "ey": ("ី", "ៃ", "េ"),
    "eu": ("ឺ", "ឹ", "ឿ", "ើ"), "ue": ("ឹ", "ឺ", "ឿ"), "ir": ("ឹ",),
    "er": ("ើ", "ឺ"), "o": ("ុ", "ូ", "ោ", ""), "u": ("ុ", "ូ", "ួ"),
    "ou": ("ូ", "ួ", "ោ", "ុ"), "uo": ("ួ",), "oo": ("ូ", "ោ"),
    "oeu": ("ឿ", "ើ"), "oe": ("ើ", "ឿ"), "ie": ("ៀ", "ី"),
    "ia": ("ៀ", "ា"), "ae": ("ែ", "េ"), "ai": ("ៃ",), "ay": ("ៃ", "ាយ"),
    "ao": ("ោ", "ៅ"), "av": ("ៅ",), "au": ("ៅ",), "ov": ("ៅ",),
    "om": ("ំ", "ុំ", "ុម"), "um": ("ុំ", "ំ", "ុម"),
    "am": ("ាំ", "ាម", "ំ"), "ean": ("ាន", "ាំ", "ៀន"),
    "oam": ("ាំ",), "ah": ("ះ", "ាហ"), "eah": ("ះ", "ាហ"),
    "oh": ("ុះ", "ោះ"), "uh": ("ុះ",), "os": ("ុះ", "ោះ"),
    "us": ("ុះ",), "eh": ("េះ", "ះ"), "ih": ("េះ",),
    "es": ("េះ",), "is": ("េះ",), "uoh": ("ោះ",), "uos": ("ោះ",),
    "ouh": ("ោះ",), "ous": ("ោះ",), "ee": ("ី", "េ"),
    "ua": ("ួ",), "uy": ("ុយ", "ួយ"), "oy": ("ោយ", "ុយ"),
}
INDEPENDENT = {
    "ei": ("ឥ", "ឦ"), "i": ("ឥ", "ឦ"), "e": ("ឥ", "ឯ"), "eu": ("ឥ",),
    "u": ("ឧ", "ឩ"), "ov": ("ឪ",), "ru": ("ឫ", "ឬ"), "reu": ("ឫ", "ឬ"),
    "leu": ("ឭ", "ឮ"), "ae": ("ឯ",), "ai": ("ឰ",),
    "ao": ("ឱ", "ឲ"), "av": ("ឳ",), "aov": ("ឳ",),
}
CODAS = {
    "": ("",), "k": ("ក", "គ", "ក់"), "ng": ("ង",), "nh": ("ញ",),
    "ch": ("ច",), "t": ("ត", "ទ", "ត់"), "p": ("ប", "ព", "ប់"),
    "m": ("ម",), "n": ("ន", "ណ"), "l": ("ល",), "r": ("រ",),
    "s": ("ស", "ះ"), "h": ("ហ", "ះ"), "y": ("យ",), "v": ("វ",),
    "w": ("វ",), "b": ("ប",), "d": ("ដ", "ត"),
}
MAX_RULE_WORD = 24
BEAM = 32
STARTS = {**ONSETS, **CLUSTERS}


def _best(items, limit=BEAM):
    table = {}
    for text, cost in items:
        table[text] = min(cost, table.get(text, float("inf")))
    return sorted(table.items(), key=lambda item: (item[1], item[0]))[:limit]


@lru_cache(maxsize=2048)
def _syllables(word: str, start: int) -> Tuple:
    """Transitions consuming a complete onset, nucleus and optional final."""
    out = []
    for roman, bases in STARTS.items():
        if not word.startswith(roman, start):
            continue
        middle = start + len(roman)
        for vowel, marks in NUCLEI.items():
            if not word.startswith(vowel, middle):
                continue
            end = middle + len(vowel)
            for final, endings in CODAS.items():
                if not word.startswith(final, end):
                    continue
                stop = end + len(final)
                # A vowel that itself ends in a consonant/sound closes the syllable.
                for i, base in enumerate(bases):
                    for j, mark in enumerate(marks):
                        if final and mark and (mark[-1] in "យរមនំះ"):
                            continue
                        for k, coda in enumerate(endings):
                            cost = 1.4 + .24*i + .19*j + .19*k
                            if final and vowel + final in NUCLEI:
                                cost += .3
                            if not final and mark == "័":
                                continue
                            if final and stop < len(word) and word[stop] in "aeiou":
                                cost += .6  # Prefer a following onset to an extra vowel carrier.
                            # Short open vowels and implicit register are productive alternatives.
                            if not mark and not final:
                                cost += .35
                            if final and coda == "ះ" and mark.endswith("ះ"):
                                continue
                            out.append((stop, base + mark + coda, cost))
    for key, spellings in INDEPENDENT.items():
        if word.startswith(key, start):
            for i, spelling in enumerate(spellings):
                out.append((start + len(key), spelling, 1.7 + .2*i))
    # Cap transitions separately per destination; no partial output is accepted.
    grouped: Dict[int, List[Tuple[str, float]]] = {}
    for end, spelling, cost in out:
        grouped.setdefault(end, []).append((spelling, cost))
    return tuple((end, s, c) for end, group in sorted(grouped.items()) for s, c in _best(group, 16))


@lru_cache(maxsize=1024)
def syllable_candidates(roman: str) -> Tuple[Tuple[str, float], ...]:
    word = roman.replace("'", "")
    if not word.isascii() or not word.isalpha() or len(word) > MAX_RULE_WORD:
        return ()
    if word in STARTS:
        return tuple((base, 1.4 + .24*i) for i, base in enumerate(STARTS[word]))
    states = [[] for _ in range(len(word)+1)]
    states[0] = [("", 0.0)]
    for start in range(len(word)):
        if not states[start]:
            continue
        states[start] = _best(states[start])
        for end, spelling, cost in _syllables(word, start):
            states[end].extend((prefix + spelling, previous + cost)
                               for prefix, previous in states[start])
        states[start].clear()
    return tuple(_best(states[-1]))
