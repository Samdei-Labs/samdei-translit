"""Mode-aware, local Roman-to-Khmer candidate generation."""

import json
import re
import sqlite3
import threading
from contextlib import closing
from collections.abc import Mapping
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from .model_provider import DEFAULT_MODEL, LocalSamdeiProvider
from .normalization import (
    TransliterationInputError, canonical_candidate_key, normalize_khmer,
    matches_input, normalize_roman, registered_spelling, try_normalize_roman, valid_candidate,
)
from .phonetics import match_cost
from .rules import syllable_candidates
from .types import DictionaryInput, Mode, Registry, Result
from .emoji import compose, split_input

MODES = ("auto", "text", "name", "place")
MAX_CANDIDATES = 20
DEFAULT_CANDIDATES = 5
SEARCH_WIDTH = 32
MAX_USER_ENTRIES = 2000
MAX_REGISTRY_ENTRIES = 2000
PUNCTUATION = {",": " ", ".": "។", ";": ";", ":": ":", "!": "!", "?": "?"}
SOURCE_ORDER = ("user_dictionary", "registered_person", "registered_place", "dictionary",
                "samdei_model", "keyboard_lexicon", "phonetic", "syllable_rule", "repetition_rule")

# RRF weights are ranking policy (not learned probabilities). Each source
# contributes at most once to an equivalent spelling.
WEIGHTS = {
    "auto": (7, 5, 5, 4.0, 4.5, 2.8, 1.4, .75, 1.0),
    "text": (7, 0, 0, 3.5, 5.0, 2.8, 1.2, .65, 1.0),
    "name": (7, 6, 1.7, 3.8, 3.4, 2.3, 1.5, 1.1, .75),
    "place": (7, 1.7, 6, 3.8, 3.4, 2.3, 1.5, 1.1, .75),
}


@dataclass(frozen=True)
class Proposal:
    text: str
    cost: float
    evidence: Tuple[Tuple[str, str], ...]
    # Number of input tokens represented by each source, for mixed spans.
    coverage: Tuple[Tuple[str, int], ...]
    # Only explicit registered spans may consume an arbitrary numeric alias.
    # None means that the original query must be checked in full.
    check_input: str | None = None


def _piece(text, cost, source, count, reason):
    return Proposal(text, cost, ((source, reason),), ((source, count),))


def _append(left, right, separator, check_span=None):
    texts = left.text + (separator if left.text else "") + right.text
    coverage = defaultdict(int, left.coverage)
    for source, count in right.coverage:
        coverage[source] += count
    check = None if check_span is None else ((left.check_input or "") + " " + check_span).strip()
    return Proposal(texts, left.cost + right.cost, left.evidence + right.evidence,
                    tuple(sorted(coverage.items())), check)


def _beam(options, cap=SEARCH_WIDTH):
    # Keep source-distinct alternatives until final fusion. Equivalent paths
    # with the same evidence family take the cheapest route.
    best = {}
    # Ranking is independent of the canonical key. Once we have 'cap'
    # distinct paths, no later path can displace one already selected.
    for option in sorted(options, key=lambda item: (item.cost, item.text, item.coverage)):
        key = (canonical_candidate_key(option.text), tuple(source for source, _ in option.coverage))
        best.setdefault(key, option)
        if len(best) == cap:
            break
    return list(best.values())


class UserDictionary:
    """Personal mappings supplied explicitly by the API caller/operator."""

    def __init__(self, path=None):
        if path is not None and not str(path):
            raise TransliterationInputError("dictionary_path cannot be empty")
        self.path = str(Path(path).expanduser().absolute()) if path is not None and str(path) != ":memory:" else None
        self._entries = []
        self._lock = threading.Lock()
        if self.path:
            with closing(sqlite3.connect(self.path)) as con, con:
                con.execute("PRAGMA trusted_schema=OFF")
                con.execute("""CREATE TABLE IF NOT EXISTS samdei_user_words
                            (roman TEXT NOT NULL, khmer TEXT NOT NULL,
                             PRIMARY KEY(roman, khmer))""")

    def _connect(self):
        # A removed database must not be silently replaced with an empty file.
        con = sqlite3.connect(Path(self.path).as_uri() + "?mode=rw", uri=True, timeout=5)
        con.execute("PRAGMA trusted_schema=OFF")
        return con

    @staticmethod
    def _pair(roman, khmer):
        key = normalize_roman(roman)
        if "+" in key or "-" in key:
            raise TransliterationInputError("signed numbers cannot be dictionary aliases")
        if len(key) > 40 or len(key.split()) > 4 or any(c in PUNCTUATION for c in key):
            raise TransliterationInputError("dictionary keys must be at most 4 words and 40 characters")
        spelling = registered_spelling(khmer) if isinstance(khmer, str) else None
        if not spelling:
            raise TransliterationInputError("'khmer' must be a well-formed Khmer spelling")
        return key, spelling

    def register(self, roman: str, khmer: str) -> dict[str, str]:
        key, spelling = self._pair(roman, khmer)
        self._save([(key, spelling)])
        return {"roman": key, "khmer": spelling}

    def register_many(self, mapping: DictionaryInput) -> int:
        """Atomically add roman -> spelling or roman -> list of spellings."""
        if not isinstance(mapping, Mapping):
            raise TransliterationInputError("a mapping is required")
        pairs = {}
        total = 0
        for key, values in mapping.items():
            if isinstance(values, str):
                values = [values]
            if not isinstance(values, (list, tuple)) or not values:
                raise TransliterationInputError("provide one or more spellings per key")
            total += len(values)
            if total > MAX_USER_ENTRIES:
                raise TransliterationInputError("too many submitted dictionary pairs")
            for value in values:
                pairs[self._pair(key, value)] = None
        return self._save(list(pairs))

    def _save(self, pairs):
        with self._lock:
            if self.path:
                with closing(self._connect()) as con, con:
                    con.execute("BEGIN IMMEDIATE")
                    con.executemany("INSERT OR IGNORE INTO samdei_user_words (roman,khmer) VALUES (?,?)", pairs)
                    if con.execute("SELECT count(*) FROM samdei_user_words").fetchone()[0] > MAX_USER_ENTRIES:
                        raise TransliterationInputError("user dictionary is full")
                    return con.total_changes
            merged = list(dict.fromkeys(self._entries + pairs))
            if len(merged) > MAX_USER_ENTRIES:
                raise TransliterationInputError("user dictionary is full")
            added = len(merged) - len(self._entries)
            self._entries = merged
            return added

    def entries(self, *, keys=None):
        """Return matching pairs in insertion order, limited to this dictionary."""
        with self._lock:
            if self.path:
                sql = "SELECT roman, khmer FROM samdei_user_words"
                params = () if keys is None else tuple(keys)
                if keys is not None:
                    sql += " WHERE roman IN (" + ",".join("?" for _ in params) + ")"
                with closing(self._connect()) as con:
                    rows = con.execute(sql + " ORDER BY rowid LIMIT ?", (*params, MAX_USER_ENTRIES+1)).fetchall()
                if len(rows) > MAX_USER_ENTRIES:
                    raise TransliterationInputError("user dictionary exceeds capacity")
                return [(key, value) for key, value in rows
                        if isinstance(key, str) and isinstance(value, str) and registered_spelling(value) == value]
            return [pair for pair in self._entries if keys is None or pair[0] in keys]


class Transliterator:
    """Candidate engine with optional (source, roman, khmer) registry callback."""

    def __init__(self, dictionary_path: str | Path | None = None, registry: Registry | None = None,
                 model: bool | LocalSamdeiProvider | None = None):
        if registry is not None and not callable(registry):
            raise TransliterationInputError("registry must be a callable")
        if model is not None and type(model) is not bool and not callable(getattr(model, "generate", None)):
            raise TransliterationInputError("model must be a boolean or a provider")
        self.user_dictionary = UserDictionary(dictionary_path)
        self.registry = registry
        self.model = DEFAULT_MODEL if model is None or model is True else model
        self._configured = model is not False
        if model is False:
            self.model = LocalSamdeiProvider(None)
        with (Path(__file__).parent / "data" / "dictionary.json").open(encoding="utf-8") as file:
            self.dictionary = json.load(file)

    def register(self, roman: str, khmer: str) -> dict[str, str]:
        return self.user_dictionary.register(roman, khmer)

    def register_many(self, mapping: DictionaryInput) -> int:
        return self.user_dictionary.register_many(mapping)

    def _indices(self, tokens):
        user = defaultdict(list)
        keys = {" ".join(tokens[i:i+n]) for i in range(len(tokens)) for n in range(1, min(4, len(tokens)-i)+1)}
        keys.update(t[:-1] for t in tokens if t.endswith("2"))
        for roman, khmer in self.user_dictionary.entries(keys=keys):
            if "+" in roman or "-" in roman:
                continue
            user[roman].append(khmer)
        return user, self.dictionary

    def _word_options(self, token, user, dictionary, allow_fuzzy):
        out = []
        if token in PUNCTUATION:
            return [Proposal(PUNCTUATION[token], 0, (), ())]
        if re.fullmatch(r"[+-]?[0-9]+(?:[,.][0-9]+)*", token):
            return [Proposal(token.translate(str.maketrans("0123456789", "០១២៣៤៥៦៧៨៩")), 0, (), ())]
        for i, spelling in enumerate(user.get(token, ())[:SEARCH_WIDTH]):
            out.append(_piece(spelling, .03*i, "user_dictionary", 1, "exact registered word"))
        for i, spelling in enumerate(dictionary.get(token, ())):
            out.append(_piece(spelling, .3+.08*i, "dictionary", 1, "exact dictionary word"))
        if allow_fuzzy and not out:
            for roman, spellings in dictionary.items():
                if " " in roman:
                    continue
                cost = match_cost(token, roman)
                if cost is not None and cost > 0:
                    for spelling in spellings[:3]:
                        out.append(Proposal(spelling, 1.4+cost,
                                            (("phonetic", "pronunciation/weighted edit match"),), (("phonetic", 1),)))
        for item, cost in syllable_candidates(token):
            out.append(_piece(item, 1.0+cost, "syllable_rule", 1, "weighted Khmer syllable transitions"))
        if token.endswith("2") and token[:-1].isalpha():
            for stem in self._word_options(token[:-1], user, dictionary, False)[:8]:
                out.append(Proposal(stem.text+"ៗ", stem.cost+.2,
                                    stem.evidence+(("repetition_rule", "trailing chat 2"),),
                                    stem.coverage+(("repetition_rule", 1),)))
        return _beam(out)

    def _lattice(self, tokens, user, dictionary, mode, rules_only=False):
        states = [[] for _ in range(len(tokens)+1)]
        states[0] = [Proposal("", 0, (), ())]
        by_token = {}
        check_spans = bool(user) and any(c.isdigit() for word in tokens for c in word)
        for start, token in enumerate(tokens):
            if not states[start]:
                continue
            # All incoming edges are known at this point. Prune only once.
            states[start] = _beam(states[start])
            edges = []
            if token not in by_token:
                if rules_only and token not in PUNCTUATION and not token[0].isdecimal() and token[0] not in "+-":
                    by_token[token] = [_piece(s, c, "syllable_rule", 1, "weighted Khmer syllable transitions")
                                       for s, c in syllable_candidates(token)]
                else:
                    by_token[token] = self._word_options(token, user, dictionary, not rules_only)
            word_options = by_token[token]
            edges.extend((start+1, opt) for opt in word_options)
            if not rules_only:
                for n in range(2, min(4, len(tokens)-start)+1):
                    key = " ".join(tokens[start:start+n])
                    for source, index, base in (("user_dictionary", user, 0), ("dictionary", dictionary, .24)):
                        for i, spelling in enumerate(index.get(key, ())[:SEARCH_WIDTH]):
                            edges.append((start+n, _piece(spelling, base+.05*i, source, n, "exact dictionary phrase")))
                if start+1 < len(tokens) and token == tokens[start+1] and token.isalpha():
                    for option in word_options[:6]:
                        edges.append((start+2, Proposal(option.text+"ៗ", option.cost+.25,
                                      option.evidence+(("repetition_rule", "repeated Roman word"),),
                                      tuple((s, 2) for s, _ in option.coverage)+(("repetition_rule", 2),))))
            for end, option in edges:
                check_span = None
                if check_spans:
                    trusted = any(s == "user_dictionary" for s, _ in option.coverage)
                    check_span = "" if trusted else " ".join(tokens[start:end])
                for prev in states[start]:
                    separator = ""
                    if mode in ("name", "place") and token not in PUNCTUATION and not prev.text.endswith(" "):
                        separator = " "
                    if prev.text and prev.text[-1].isdecimal() and (option.text[0].isdecimal() or option.text[0] in "+-"):
                        separator = " "
                    states[end].append(_append(prev, option, separator, check_span))
            states[start].clear()
        return _beam(states[-1])

    def _registry_matches(self, query, mode):
        if mode == "text" or self.registry is None:
            return []
        exact, fuzzy = {}, {}
        for i, row in enumerate(self.registry()):
            if i >= MAX_REGISTRY_ENTRIES:
                raise TransliterationInputError("registry may return at most 2000 rows")
            if not isinstance(row, (tuple, list)) or len(row) != 3:
                raise TransliterationInputError("expected (source, roman, khmer) registry rows")
            source, roman, khmer = row
            if source not in ("registered_person", "registered_place"):
                continue
            key = try_normalize_roman(roman)
            spelling = registered_spelling(khmer)
            if not key or not spelling or "+" in key or "-" in key:
                continue
            if key == query:
                exact[(source, spelling)] = _piece(spelling, 0, source, len(query.split()), "exact registered name or alias")
            elif (mode != "auto" and max(len(query), len(key)) <= 40
                  and len(query.split()) == len(key.split())):
                cost = match_cost(query, key)
                if cost is not None:
                    k = (source, spelling)
                    proposal = Proposal(spelling, cost, ((source, "phonetic registered name or alias"),
                                        ("phonetic", "weighted edit/phonetic key")), ((source, 1), ("phonetic", 1)))
                    if k not in fuzzy or cost < fuzzy[k].cost:
                        fuzzy[k] = proposal
        return list(exact.values()) + _beam([v for k, v in fuzzy.items() if k not in exact])

    def _model_proposals(self, query, count, *, gap=False):
        model_options, status = self.model.generate(query)
        proposals = []
        seen = set()
        for opt in model_options:
            spelling = normalize_khmer(opt["text"])
            if not valid_candidate(spelling) or not matches_input(query, spelling):
                continue
            key = canonical_candidate_key(spelling)
            if key in seen:
                continue
            seen.add(key)
            sources = tuple(s for s in opt["sources"] if s == "samdei_model")
            reason = "model for unregistered span" if gap else "model for complete input"
            proposals.append(Proposal(spelling, float(len(proposals)),
                             tuple((s, reason) for s in sources),
                             tuple((s, count) for s in sources)))
        if not proposals and status.get("used"):
            status = {**status, "used": False, "status": "no_candidates"}
        return proposals, status

    def _short_fallback(self, query, model):
        """Keyboard-style short word fallback using only our general lexicon."""
        if not model or len(query) > 20 or not query.isalpha():
            return []
        top = model[0].text
        if not all("ក" <= ch <= "្" for ch in top):
            return []
        known = {word for values in self.dictionary.values() for word in values}
        if top in known:
            return []
        def skeleton(text):
            return "".join(c for c in text if "ក" <= c <= "ឳ" or c == "្")

        key = skeleton(top)
        if len(key) < 2:
            return []
        seen = {canonical_candidate_key(p.text) for p in model}
        alternatives = sorted(s for s in known if skeleton(s) == key and canonical_candidate_key(s) not in seen)
        return [_piece(s, i, "keyboard_lexicon", len(query.split()), "short-word Khmer skeleton match")
                for i, s in enumerate(alternatives[:2])]

    def _registered_model_mix(self, tokens, user, mode):
        """Longest exact user-dictionary spans plus converted intervening gaps."""
        if not user or len(tokens) < 2:
            return []
        spans = []
        pending = 0
        start = 0
        while start < len(tokens):
            match = next((n for n in range(min(4, len(tokens)-start), 0, -1)
                          if " ".join(tokens[start:start+n]) in user), 0)
            if not match:
                start += 1
                continue
            if pending < start:
                spans.append((pending, start, None))
            spans.append((start, start+match, user[" ".join(tokens[start:start+match])]))
            start += match
            pending = start
        if not spans or pending == len(tokens) and len(spans) == 1:
            return []
        if pending < len(tokens):
            spans.append((pending, len(tokens), None))
        beam = [Proposal("", 0, (), ())]
        gaps = {}
        for start, end, values in spans:
            if values is not None:
                options = [_piece(value, i*.1, "user_dictionary", end-start, "exact user phrase")
                           for i, value in enumerate(values[:SEARCH_WIDTH])]
            else:
                # Keep punctuation adjoining a personal entry out of the
                # model. A comma in isolation can turn into an unrelated word.
                left, right = start, end
                while left < right and tokens[left] in PUNCTUATION:
                    left += 1
                while right > left and tokens[right-1] in PUNCTUATION:
                    right -= 1
                prefix = "".join(PUNCTUATION[t] for t in tokens[start:left])
                suffix = "".join(PUNCTUATION[t] for t in tokens[right:end])
                if left == right:
                    options = [Proposal(prefix, 0, (), ())]
                else:
                    gap = " ".join(tokens[left:right])
                    if gap not in gaps:
                        if len(gaps) >= 3:
                            return []
                        group, _ = self._model_proposals(gap, right-left, gap=True)
                        gaps[gap] = group[:8]
                    options = [Proposal(prefix + p.text + suffix, p.cost, p.evidence, p.coverage)
                               for p in gaps[gap]]
            if not options:
                return []
            separator = " " if mode in ("name", "place") and tokens[start] not in PUNCTUATION else ""
            check_span = "" if values is not None else " ".join(tokens[start:end])
            beam = _beam([_append(a, b, separator, check_span) for a in beam for b in options])
        return beam

    def candidates(self, text: str, mode: Mode = "auto", max_candidates: int = DEFAULT_CANDIDATES,
                   explain: bool = False) -> Result:
        if not isinstance(mode, str) or mode not in MODES:
            raise TransliterationInputError("'mode' must be auto, text, name, or place")
        if type(max_candidates) is not int or not 1 <= max_candidates <= MAX_CANDIDATES:
            raise TransliterationInputError("'max_candidates' must be an integer from 1 to 20")
        if type(explain) is not bool:
            raise TransliterationInputError("'explain' must be boolean")
        parts = split_input(text)
        if parts is not None:
            return compose(text, parts, mode, max_candidates, explain, self._plain,
                           SEARCH_WIDTH, self._configured)
        return self._plain(text, mode, max_candidates, explain)

    def _plain(self, text, mode, max_candidates, explain):
        query = normalize_roman(text)
        tokens = query.split()
        count = len(tokens)
        user, dictionary = self._indices(tokens)
        direct = [_piece(s, i, "user_dictionary", count, "exact user entry")
                  for i, s in enumerate(user.get(query, ())[:SEARCH_WIDTH])]
        registry = self._registry_matches(query, mode)
        lexical = self._lattice(tokens, user, dictionary, mode)
        rules = self._lattice(tokens, {}, {}, mode, rules_only=True)
        model, status = self._model_proposals(query, count)
        fallback = self._short_fallback(query, model)
        mixed = self._registered_model_mix(tokens, user, mode) if status.get("available") else []
        if any(("samdei_model", "model for unregistered span") in p.evidence for p in mixed):
            status = {**status, "used": True, "partial_used": True}
            if status["status"] == "no_candidates":
                status["status"] = "partial"
        weights = dict(zip(SOURCE_ORDER, WEIGHTS[mode]))
        fused = {}
        checked = {}
        # Rank each source independently; then use the best contribution per
        # source, even when it appeared in multiple paths or alias records.
        for stream in (direct, registry, lexical, rules, model, mixed, fallback):
            source_ranks = defaultdict(dict)
            for proposal in sorted(stream, key=lambda p: (p.cost, p.text)):
                if proposal.text not in checked:
                    normalized = normalize_khmer(proposal.text)
                    checked[proposal.text] = normalized if valid_candidate(normalized) else None
                spelling = checked[proposal.text]
                if not spelling:
                    continue
                # Explicit aliases have user-defined meanings. Approximate
                # registry matches and generated gaps never inherit this trust.
                check = query if proposal.check_input is None else proposal.check_input
                if stream is direct or (stream is registry and proposal.cost == 0):
                    check = ""
                if not matches_input(check, spelling):
                    continue
                key = canonical_candidate_key(spelling)
                candidate = fused.setdefault(key, {"text": spelling, "scores": {}, "reasons": {},
                                                   "priority": 0, "display": -1.0, "support": {}})
                covered = defaultdict(int)
                for source, n in proposal.coverage:
                    covered[source] += n
                for source, reason in proposal.evidence:
                    if not weights.get(source):
                        continue
                    ranks = source_ranks[source]
                    rank = ranks.setdefault(key, len(ranks)+1)
                    fraction = min(1, covered[source]/count)
                    if source.startswith("registered_") and reason.startswith("phonetic"):
                        fraction = min(.45, fraction)
                    contribution = weights[source]*fraction/(10+rank)
                    if contribution > candidate["scores"].get(source, 0):
                        candidate["scores"][source] = contribution
                        candidate["support"][source] = {"source_rank": rank,
                                                        "covered_tokens": min(count, covered[source])}
                    candidate["reasons"].setdefault(source, set()).add(reason)
                    priority = 0
                    if source == "user_dictionary":
                        priority = 4 if stream is direct else 2
                    elif source.startswith("registered_") and reason.startswith("exact registered") and (
                        mode == "auto" or (mode == "name" and source == "registered_person")
                        or (mode == "place" and source == "registered_place")
                    ):
                        priority = 3
                    display = priority + contribution
                    if display > candidate["display"]:
                        candidate["text"], candidate["display"] = spelling, display
                    candidate["priority"] = max(candidate["priority"], priority)
        for value in fused.values():
            # Capped agreement reduces correlated evidence (e.g. dictionary
            # and rule variants) while keeping each supporting source visible.
            scores = sorted(value["scores"].values(), reverse=True)
            agreement = min(scores[0]*.5, sum(scores[1:])*.5) if scores else 0
            value["score"] = value["priority"] + scores[0] + agreement if scores else 0
        ordered = sorted((v for v in fused.values() if v["scores"]),
                         key=lambda v: (-v["priority"], -v["score"], canonical_candidate_key(v["text"])))
        result = []
        for rank, value in enumerate(ordered[:max_candidates], 1):
            item = {"rank": rank, "text": value["text"], "score": round(value["score"], 6),
                    "sources": [s for s in SOURCE_ORDER if s in value["scores"]]}
            if explain:
                item["reasons"] = [{"source": s, **value["support"][s],
                                    "details": sorted(value["reasons"][s])} for s in item["sources"]]
            result.append(item)
        return {"input": text, "mode": mode, "candidates": result,
                "has_more": len(ordered) > max_candidates, "model_status": status}
