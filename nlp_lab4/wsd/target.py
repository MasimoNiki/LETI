"""Чтение отметки [[слово]] и токенизация без сторонних библиотек."""

import re
from dataclasses import dataclass


# Буквы Unicode; допускаются дефис и апостроф внутри слова.
# Числа и знак подчёркивания в слова не включаем.
WORD_PATTERN = re.compile(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*", re.UNICODE)


class TargetInputError(ValueError):
    """Некорректная отметка целевого слова."""


@dataclass(frozen=True)
class MarkedText:
    text: str
    target: str
    target_start: int
    target_end: int


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int


def tokenize(text: str) -> list[Token]:
    """Вернуть слова с позициями в исходной строке; пунктуацию пропустить."""
    return [Token(m.group(), m.start(), m.end()) for m in WORD_PATTERN.finditer(text)]


def parse_marked_text(source: str) -> MarkedText:
    """Удалить одну пару [[...]] и сохранить точное положение целевого слова."""
    if source.count("[[") != 1 or source.count("]]") != 1:
        raise TargetInputError("Отметьте ровно одно слово: Он получил [[оценку]].")

    opening = source.index("[[")
    closing = source.index("]]")
    if closing < opening:
        raise TargetInputError("Закрывающие скобки должны идти после открывающих.")

    target = source[opening + 2 : closing]
    if not WORD_PATTERN.fullmatch(target):
        raise TargetInputError("Внутри [[...]] должно быть одно слово без пробелов.")

    before = source[:opening]
    after = source[closing + 2 :]
    if any(char in before + after for char in "[]"):
        raise TargetInputError("Обнаружены лишние квадратные скобки.")

    text = before + target + after
    start = len(before)
    end = start + len(target)
    if not any(t.start == start and t.end == end for t in tokenize(text)):
        raise TargetInputError("Отметьте целое слово, а не его часть.")

    return MarkedText(text, target, start, end)
