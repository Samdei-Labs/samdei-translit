"""Adapted from Samdei Type 1.0.2 (Apache-2.0), lm.py, rerank.py and pipeline.py.
Only the local Mini word bigram LM and CPU ONNX backend are retained.
"""
import gzip
import json
import math

from khmercut import tokenize

from .onnx_infer import OnnxConverter, ort
from .utn61 import clean_nbest

BACKOFF = 0.4


class WordLM:
    FORMAT = "samdei-type-wordlm"

    def __init__(self, unigrams: dict[str, int], bigrams: dict[tuple[str, str], int], total: int):
        self.uni, self.bi, self.total = unigrams, bigrams, total

    @classmethod
    def load(cls, path: str) -> "WordLM":
        """Gzipped JSON: {"format": "samdei-type-wordlm", "version": 1, "total": N, "unigrams": {word: count},
        "bigrams": [[word1, word2, count], ...]}."""
        with gzip.open(path, "rt", encoding="utf-8") as f:
            obj = json.load(f)
        if obj.get("format") != cls.FORMAT:
            raise ValueError(f"{path}: not a Samdei Type word LM file")
        return cls(obj["unigrams"], {(a, b): c for a, b, c in obj["bigrams"]}, obj["total"])

    def logprob(self, text: str) -> tuple[float, int]:
        """(log probability, number of out-of-vocabulary words)."""
        toks = ["<s>"] + [t for t in tokenize(text) if not t.isspace()] + ["</s>"]
        lp, oov = 0.0, 0
        V = len(self.uni) + 1
        for a, b in zip(toks, toks[1:]):
            nb = self.bi.get((a, b), 0)
            if nb and self.uni.get(a):
                lp += math.log(nb / self.uni[a])
            else:
                nu = self.uni.get(b, 0)
                oov += nu == 0
                lp += math.log(BACKOFF) + math.log((nu + 0.1) / (self.total + 0.1 * V))
        return lp, oov


class Decoder:
    def __init__(self, folder):
        config = json.loads((folder / "rerank.json").read_text(encoding="utf-8"))
        self.beam = config["beam"]
        self.max_words = config["chunk_max_words"]
        weights = config["rerank_weights"]
        if config["backend"] != "onnx" or weights["char"] or weights["channel"]:
            raise ValueError("Unsupported Mini configuration")
        self.word = weights["word"]
        self.oov = weights["oov"]
        self.lm = WordLM.load(folder / config["word_lm"])
        ort.disable_telemetry_events()
        self.graphs = OnnxConverter(folder / "onnx")

    def nbest(self, piece):
        ranked = []
        for text, lp in self.graphs.beam(piece, k=self.beam):
            word_lp, unknown = self.lm.logprob(text)
            ranked.append((text, lp + self.word * word_lp - self.oov * unknown))
        ranked.sort(key=lambda pair: -pair[1])
        return clean_nbest(ranked, fallback=piece)
