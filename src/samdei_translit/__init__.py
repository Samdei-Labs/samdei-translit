"""Samdei Translit: local Romanized Khmer candidate API."""

import os
import threading

from .normalization import TransliterationInputError
from .service import Transliterator, UserDictionary
from .types import DictionaryInput, Mode, Result

__version__ = "0.1.6"
__all__ = ["candidates", "register", "register_many", "Transliterator", "TransliterationInputError", "UserDictionary"]
_default_engine = None
_lock = threading.Lock()


def _engine():
    global _default_engine
    with _lock:
        if _default_engine is None:
            _default_engine = Transliterator(dictionary_path=os.environ.get("SAMDEI_TRANSLIT_DICTIONARY"))
        return _default_engine


def candidates(text: str, mode: Mode = "auto", max_candidates: int = 5, explain: bool = False) -> Result:
    """Rank up to 1–20 complete Khmer spellings. Invalid input raises TransliterationInputError."""
    return _engine().candidates(text, mode=mode, max_candidates=max_candidates, explain=explain)


def register(roman: str, khmer: str) -> dict[str, str]:
    """Register one spelling in the default dictionary. Repeated pairs are idempotent."""
    return _engine().register(roman, khmer)


def register_many(mapping: DictionaryInput) -> int:
    """Add a batch atomically and return the number of new spelling pairs."""
    return _engine().register_many(mapping)
