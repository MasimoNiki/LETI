"""Собственный подсчёт неперекрывающихся совпадений с весом n²."""

from dataclasses import dataclass

from .preprocessing import GlossToken


@dataclass(frozen=True)
class Match:
    phrase: tuple[str, ...]
    left_start: int
    right_start: int

    @property
    def points(self) -> int:
        return len(self.phrase) ** 2


@dataclass(frozen=True)
class Overlap:
    score: int
    matches: tuple[Match, ...]


def gloss_overlap(
    left: tuple[GlossToken | None, ...],
    right: tuple[GlossToken | None, ...],
) -> Overlap:
    """Сначала длиннейшая фраза; при равенстве — более ранние позиции.

    Использованные позиции маскируются, а не удаляются: оставшиеся слова
    не становятся искусственно соседними. Начало и конец совпадения
    должны быть содержательными словами.
    """
    used_left, used_right = set(), set()
    matches = []
    while True:
        best_length, best_i, best_j = 0, 0, 0
        for i, first in enumerate(left):
            if i in used_left or first is None or not first.content:
                continue
            for j, second in enumerate(right):
                if j in used_right or second is None or not second.content:
                    continue
                length = 0
                while i + length < len(left) and j + length < len(right):
                    a, b = left[i + length], right[j + length]
                    if (i + length in used_left or j + length in used_right
                            or a is None or b is None or a.lemma != b.lemma):
                        break
                    length += 1
                    if a.content and b.content and length > best_length:
                        best_length, best_i, best_j = length, i, j
        if best_length == 0:
            break
        phrase = tuple(t.lemma for t in left[best_i:best_i + best_length])
        matches.append(Match(phrase, best_i, best_j))
        used_left.update(range(best_i, best_i + best_length))
        used_right.update(range(best_j, best_j + best_length))
    return Overlap(sum(m.points for m in matches), tuple(matches))
