"""Roman pronunciation keys and bounded weighted Damerau-Levenshtein."""

import re

_VOWELS = set("aeiou")
_CONFUSIONS = (set("kg"), set("td"), set("bp"), set("vw"), set("cj"), set("iy"))


def phonetic_key(value):
    value = value.replace(" ", "").replace("'", "")
    for old, new in (("chh", "ch"), ("kh", "k"), ("ph", "p"), ("th", "t"),
                     ("sh", "s"), ("ee", "i"), ("ey", "ei"), ("ou", "u"),
                     ("oo", "u"), ("w", "v")):
        value = value.replace(old, new)
    return re.sub(r"(.)\1+", r"\1", value)


def skeleton(value):
    return "".join(c for c in phonetic_key(value) if c not in _VOWELS)


def weighted_distance(a, b):
    """Optimal string alignment: adjacent transposition; cheap vowel changes."""
    def substitution(x, y):
        if x == y:
            return 0.0
        if (x in _VOWELS and y in _VOWELS) or any({x, y} <= pair for pair in _CONFUSIONS):
            return .45
        return 1.0
    rows = [[float(j) for j in range(len(b)+1)]]
    for i, x in enumerate(a, 1):
        row = [float(i)]
        prev = rows[-1]
        for j, y in enumerate(b, 1):
            cost = min(prev[j]+1, row[j-1]+1, prev[j-1]+substitution(x, y))
            if i > 1 and j > 1 and a[i-2] == y and b[j-2] == x:
                cost = min(cost, rows[-2][j-2]+.7)
            row.append(cost)
        rows.append(row)
    return rows[-1][-1]


def match_cost(query, candidate):
    """No broad fuzzy matches for 1–3 letters, especially abbreviations."""
    if query == candidate:
        return 0.0
    a, b = phonetic_key(query), phonetic_key(candidate)
    if min(len(a), len(b)) < 4:
        return None
    if a == b:
        return .12
    if abs(len(a)-len(b)) > 1:
        return None  # Two insertions/deletions already exceed the largest threshold (1.95).
    distance = weighted_distance(a, b)
    sa = skeleton(query)
    same_skeleton = len(sa) >= 2 and sa == skeleton(candidate)
    threshold = 1.0 if min(len(a), len(b)) < 7 else 1.6
    if same_skeleton:
        threshold += .35
    if distance > threshold:
        return None
    return distance + (.3 if not same_skeleton else .1)
