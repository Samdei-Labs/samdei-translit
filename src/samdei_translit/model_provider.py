"""Local-only Mini. Input splitting adapted from Samdei Type 1.0.2 evaluation.py."""
import hashlib
import math
import re
import threading
from pathlib import Path

from .normalization import canonical_candidate_key, matches_input, normalize_khmer, valid_candidate

ASSETS = Path(__file__).parent / "_mini" / "assets"
WIDTH = 32

# Pinned release files, checked before parsing config, decompressing or
# initializing a native session. These are integrity checks, not signatures.
_ASSETS = {
    "rerank.json": (976, "b0068250fba1f60c533e2e383a974c2c34319129d17828068b293b58696e851b"),
    "onnx/vocab.json": (3366, "27dd60aa791eeb7741f160b0ffb7b29795611b8205e6f7e8debba91465f74834"),
    "onnx/encoder_kv.int8.onnx": (5281632, "78a84190e2cff005e34b64cc0c8e5cc15420feb456a850f8a70430bfa5ae9658"),
    "onnx/decoder_step.int8.onnx": (2113091, "ca791897d8bb30b380bddcc5b0a1a1332d7a38bf44903f556d3fa69547f342d1"),
    "lm/wordfull_nowiki_p25.json.gz": (1213177, "6acd33fa23ef4b0c77318d53823212a46cdc87eb21d786603421453886ef4051"),
}


class AssetIntegrityError(ValueError):
    """A bundled model file does not match the supported release."""


def _verify_assets(folder):
    for name, (size, digest) in _ASSETS.items():
        path = folder / name
        if path.stat().st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise AssetIntegrityError(name)


def chunk_source(s: str, max_words: int = 8) -> list[str]:
    """Split a romanized message into pieces of at most max_words words, also breaking after punctuation.

    The models were trained on short pieces (median 26 characters), so long messages are decoded piece by piece
    and the outputs joined with a space (as pipeline.Converter does)."""
    out, cur = [], []
    for tok in s.split():
        cur.append(tok)
        if len(cur) >= max_words or tok[-1] in ",.;:?!\u17d4":
            out.append(" ".join(cur))
            cur = []
    if cur:
        out.append(" ".join(cur))
    return out or [s]


def combine(lists):
    """Keep the highest scoring distinct full paths after each segment.

    Each extension consumes exactly one piece. Scores already include the LM.
    Do not reuse a partial beam if a piece cannot be decoded.
    """
    beam = [("", 0.0)]
    for options in lists:
        paths = {}
        for prefix, score in beam:
            for text, delta in options:
                # The upstream decoder uses -inf for a raw-input fallback.
                # A failed piece is not evidence for a complete model output.
                if not text.strip() or not math.isfinite(delta):
                    continue
                joined = (prefix + " " + text).strip()
                key = canonical_candidate_key(joined)
                total = score + delta
                if key not in paths or total > paths[key][1]:
                    paths[key] = (joined, total)
        beam = sorted(paths.values(), key=lambda pair: -pair[1])[:WIDTH]
        if not beam:
            return []
    return [normalize_khmer(text) for text, _ in beam if text]


class LocalSamdeiProvider:
    def __init__(self, folder=ASSETS):
        self.folder = folder
        self._decoder = None
        self._lock = threading.Lock()

    def generate(self, query):
        status = {"backend": "onnx", "version": "v4.0", "configured": self.folder is not None,
                  "available": False, "used": False, "piece_count": 0}
        if self.folder is None:
            return [], dict(status, status="disabled")
        # The lexical lattice tokenizes punctuation separately. Restore it on
        # the previous word before applying the published 8-word chunk rule.
        text = re.sub(r" +([,.;:?!])", r"\1", query)
        try:
            with self._lock:
                if self._decoder is None:
                    _verify_assets(self.folder)
                    from ._mini.decoder import Decoder
                    self._decoder = Decoder(self.folder)
                status["available"] = True
                pieces = chunk_source(text, self._decoder.max_words)
                status["piece_count"] = len(pieces)
                # Avoid decoding repeated chunks twice. Keep tokens local to this call.
                decoded = {p: [(s, score) for s, score in self._decoder.nbest(p)
                               if matches_input(p, s)] for p in dict.fromkeys(pieces)}
                options = [decoded[p] for p in pieces]
            complete = combine(options)
        except (ImportError, FileNotFoundError, AssetIntegrityError) as exc:
            return [], dict(status, status="unavailable", detail=type(exc).__name__)
        except Exception as exc:
            # Native runtime exception types differ across ORT versions.
            return [], dict(status, status="error", detail=type(exc).__name__)
        rows = [{"text": s, "sources": ["samdei_model"]} for s in complete
                if valid_candidate(s) and matches_input(query, s)]
        return rows, dict(status, used=bool(rows), status="used" if rows else "no_candidates")


# Share immutable model weights across independent personal dictionaries.
DEFAULT_MODEL = LocalSamdeiProvider()
