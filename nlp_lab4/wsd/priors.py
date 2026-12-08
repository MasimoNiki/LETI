"""Необязательная частотная подсказка, обученная только на train-документах."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from .thesaurus import canonical

DEFAULT_PRIORS_PATH = Path(__file__).resolve().parents[1] / 'data/rusemcor/train_priors.json'


@dataclass(frozen=True)
class FrequencyChoice:
    synset_id: str
    count: int
    total: int
    source: str
    tied_ids: tuple


def select_mfs(candidate_ids, counts):
    """Одна политика для базовой линии и резерва: максимум частоты, затем ID.

    Частоты учитываются только для уже найденных словарных кандидатов.
    Без train-наблюдений это явно помеченный min-ID, а не частотное знание.
    """
    ids = tuple(candidate_ids)
    if not ids:
        return None
    maximum = max(counts.get(sid, 0) for sid in ids)
    tied = tuple(sorted((sid for sid in ids if counts.get(sid, 0) == maximum),
                        key=lambda sid: (int(sid.rsplit('-', 1)[0]), sid)))
    return FrequencyChoice(tied[0], maximum, sum(counts.get(sid, 0) for sid in ids),
                           'mfs' if maximum > 0 else 'min_id', tied)


class SensePriors:
    def __init__(self, path=DEFAULT_PRIORS_PATH):
        self.path = Path(path).resolve()
        payload = self.path.read_bytes()
        raw = json.loads(payload)
        self.counts = raw['counts']
        self.train_documents = frozenset(raw['train_documents'])
        self.sha256 = hashlib.sha256(payload).hexdigest()
        for counts in self.counts.values():
            if any(not isinstance(n, int) or n < 0 for n in counts.values()):
                raise ValueError('Частоты train должны быть целыми неотрицательными числами.')

    def for_lemma(self, lemma):
        return self.counts.get(canonical(lemma), {})
