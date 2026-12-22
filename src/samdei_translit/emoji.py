"""Keep input emoji outside the model. Compose only complete paths."""
import re
import unicodedata
import regex

from .normalization import (MAX_INPUT_CHARS, MAX_INPUT_TOKENS, MAX_TOKEN_CHARS,
                            TransliterationInputError, normalize_roman, number_syntax)

_GRAPHEME = regex.compile(r"\X")
_ATOM = r"(?:\p{Emoji_Modifier_Base}\ufe0f?\p{Emoji_Modifier}|\p{Extended_Pictographic}\ufe0f?)"
_EMOJI = regex.compile(
    rf"{_ATOM}(?:\u200d{_ATOM})*|\p{{Regional_Indicator}}{{2}}|[0-9#*]\ufe0f?\u20e3"
    r"|\U0001f3f4[\U000e0061-\U000e007a]{2,7}\U000e007f"
)
_LITERAL = re.compile(r"[0-9០-៩.,;:?!+\-−\s]+")


def split_input(text):
    """Return alternating non-emoji/emoji strings, or None for the plain path."""
    if not isinstance(text, str) or text.isascii() or len(text) > MAX_INPUT_CHARS:
        return None
    parts = []
    cursor = 0
    for m in _GRAPHEME.finditer(text):
        if _EMOJI.fullmatch(m.group()):
            parts.extend([text[cursor:m.start()], m.group()])
            cursor = m.end()
    if not parts:
        return None
    if len(unicodedata.normalize("NFKC", text).strip()) > MAX_INPUT_CHARS:
        raise TransliterationInputError("normalized input too long")
    parts.append(text[cursor:])
    return parts


def _prepare(parts):
    count = 0
    prepared = []
    for i, part in enumerate(parts):
        if i % 2:
            count += 1
            prepared.append((part, 0))
            continue
        if any(unicodedata.category(c) in ("Cc", "Cf", "Cs") and c not in "\t\n\r" for c in part):
            raise TransliterationInputError("unsupported control character")
        raw = part.strip()
        if not raw:
            prepared.append((" " if part else "", 0))
            continue
        normalized = unicodedata.normalize("NFKC", raw)
        if _LITERAL.fullmatch(normalized):
            checked = number_syntax(normalized)
            if re.search(r"[+-](?![0-9])", checked):
                raise TransliterationInputError("invalid signed number")
            fields = re.findall(r"[+-]?[0-9]+(?:[.,][0-9]+)*|[.,;:?!]", checked)
            if any(len(f) > MAX_TOKEN_CHARS for f in fields):
                raise TransliterationInputError("numeric token too long")
            count += len(fields)
            prepared.append((" ".join(part.split()) if part == raw else re.sub(r"\s+", " ", part), 0))
        else:
            n = len(normalize_roman(raw).split())
            count += n
            prepared.append((part, n))
    if count > MAX_INPUT_TOKENS:
        raise TransliterationInputError("at most 24 tokens including emoji")
    return prepared


def _status(statuses, configured):
    if not statuses:
        return dict(backend="onnx", version="v4.0", configured=configured, used=False,
                    available=False, piece_count=0, status="not_needed")
    status = dict(statuses[0])
    status["piece_count"] = sum(s.get("piece_count", 0) for s in statuses)
    status["used"] = any(s["used"] for s in statuses)
    status["available"] = any(s["available"] for s in statuses)
    if any(s.get("partial_used") for s in statuses):
        status["partial_used"] = True
    if len({s["status"] for s in statuses}) > 1:
        status["status"] = "partial" if status["used"] else next(
            (s["status"] for s in statuses if s["status"] in ("error", "unavailable")), "no_candidates")
    return status


def compose(text, parts, mode, limit, explain, convert, width, configured):
    prepared = _prepare(parts)
    cache, statuses = {}, []
    beam = [("", 0.0, ())]
    total = 0
    for part, weight in prepared:
        if not weight:
            beam = [(s + part, score, rows) for s, score, rows in beam]
            continue
        raw = part.strip()
        if raw not in cache:
            cache[raw] = convert(raw, mode, width, explain)
        group = cache[raw]
        statuses.append(group["model_status"])
        total += weight
        if not group["candidates"]:
            beam = []
            break
        before = " " if part[0].isspace() else ""
        after = " " if part[-1].isspace() else ""
        paths = [(s + before + item["text"] + after, score + weight * item["score"], rows + (item,))
                 for s, score, rows in beam for item in group["candidates"]]
        # Segment rows have already been deduplicated. Emoji delimiters cannot
        # occur inside generated rows, so distinct paths remain distinct.
        beam = sorted(paths, key=lambda path: -path[1])[:width]
    output = []
    for rank, (s, score, rows) in enumerate(beam[:limit], 1):
        sources = list(dict.fromkeys(source for row in rows for source in row["sources"]))
        sources.append("literal")
        item = dict(rank=rank, text=s.strip(), score=round(score / max(total, 1), 6), sources=sources)
        if explain:
            reasons = {}
            for row in rows:
                for reason in row["reasons"]:
                    source = reason["source"]
                    r = reasons.setdefault(source, dict(source=source, source_rank=reason["source_rank"],
                                                         covered_tokens=0, details=[]))
                    r["source_rank"] = min(r["source_rank"], reason["source_rank"])
                    r["covered_tokens"] += reason["covered_tokens"]
                    r["details"] = sorted(set(r["details"] + reason["details"]))
            reasons["literal"] = dict(source="literal", source_rank=1, covered_tokens=len(parts)//2,
                                      details=["original emoji preserved"])
            item["reasons"] = list(reasons.values())
        output.append(item)
    return dict(input=text, mode=mode, candidates=output, has_more=len(beam) > limit,
                model_status=_status(statuses, configured))
