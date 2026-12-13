"""Small language helpers for answer-language and fallback messages."""

from __future__ import annotations

import re

_HEBREW = re.compile(r"[\u0590-\u05FF]")

NOT_FOUND_EN = "Sorry, the documents do not contain that information."
NOT_FOUND_HE = "מצטערים, המידע הזה אינו מופיע במסמכים שלנו."


def is_hebrew(text: str) -> bool:
    return bool(_HEBREW.search(text))


def not_found_message(question: str) -> str:
    return NOT_FOUND_HE if is_hebrew(question) else NOT_FOUND_EN
