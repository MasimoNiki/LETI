"""Собственная адаптация расширенного Леска: n², IDF и один шаг по связям."""
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.metadata import version
from math import isclose, sqrt

from .overlap import gloss_overlap
from .preprocessing import GlossToken
from .priors import FrequencyChoice, select_mfs
from .resources import Resources
from .target import tokenize

DEFAULT_SEMANTIC_WEIGHT = 0.35
DEFAULT_PRIOR_WEIGHT = 2.0


@dataclass(frozen=True)
class Evidence:
    phrase: tuple
    points: int
    contribution: float
    source_id: str
    source: str
    relation: str
    source_text: str
    context_word: str
    context_index: int
    context_source_id: str | None
    context_text: str
    channel: str
    idf_weight: float
    field_weight: float
    context_weight: float
    distance_weight: float
    length_norm: float


@dataclass(frozen=True)
class Candidate:
    sense: object
    score: float
    literal_score: float
    semantic_score: float
    evidence: tuple
    prior_score: float = 0.0
    prior_probability: float | None = None

    @property
    def lesk_score(self):
        return self.literal_score + self.semantic_score


@dataclass(frozen=True)
class Result:
    prepared: object
    context_senses: tuple
    candidates: tuple
    best_ids: tuple
    status: str
    pure_best_ids: tuple = ()
    prior_total: int = 0
    algorithm: str = 'weighted_extended_lesk_v2'
    hybrid_best_ids: tuple = ()
    lesk_status: str = ''
    hybrid_status: str = ''
    decision_source: str = 'abstain'
    fallback_reason: str | None = None
    frequency_choice: FrequencyChoice | None = None


def winning_ids(candidates, score=lambda c: c.score):
    if not candidates:
        return ()
    top = max(score(c) for c in candidates)
    if len(candidates) > 1 and top <= 0:
        return ()
    return tuple(c.sense.id for c in candidates
                 if isclose(score(c), top, rel_tol=1e-9, abs_tol=1e-10))


class ExtendedLesk:
    def __init__(self, thesaurus, preprocessor, resources=None,
                 semantic_weight=DEFAULT_SEMANTIC_WEIGHT, priors=None,
                 prior_weight=DEFAULT_PRIOR_WEIGHT, fallback=False):
        if semantic_weight < 0 or prior_weight < 0:
            raise ValueError('Веса должны быть >= 0.')
        self.thesaurus, self.preprocessor = thesaurus, preprocessor
        preprocessor.thesaurus = thesaurus
        self.resources = resources or Resources(thesaurus, preprocessor)
        self.semantic_weight = semantic_weight
        self.priors, self.prior_weight = priors, prior_weight
        if fallback and priors is None:
            raise ValueError('Для частотного резерва нужен файл train-частот.')
        self.fallback = fallback

    @property
    def algorithm_name(self):
        if self.fallback:
            return 'weighted_extended_lesk_v3_hybrid_fallback'
        return 'weighted_extended_lesk_v3_hybrid' if self.priors else 'weighted_extended_lesk_v3'

    def metadata(self):
        return {
            'algorithm': self.algorithm_name,
            'semantic_weight': self.semantic_weight, 'prior_weight': self.prior_weight if self.priors else 0,
            'priors_sha256': self.priors.sha256 if self.priors else None,
            'spellcheck': self.preprocessor.correct_spelling,
            'fallback': {'enabled': self.fallback,
                         'eligible_statuses': ['no_overlap', 'no_context', 'tie'],
                         'policy': 'train_mfs_then_min_numeric_id',
                         'never_creates_candidates': True},
            'resource_settings': self.resources.settings,
            'versions': {name: version(name) for name in ('ruwordnet', 'pymorphy3', 'pymorphy3-dicts-ru')},
        }

    @lru_cache(maxsize=16384)
    def _find(self, lemma, pos):
        return self.thesaurus.find_senses(lemma, pos)

    @lru_cache(maxsize=8192)
    def _fields(self, sid):
        return self.resources.expanded(sid)

    @staticmethod
    def _matches(left, right, blocked):
        a = tuple(None if t and t.lemma in blocked else t for t in left)
        b = tuple(None if t and t.lemma in blocked else t for t in right)
        shared = {t.lemma for t in a if t and t.content} & {t.lemma for t in b if t and t.content}
        return gloss_overlap(a, b).matches if shared else ()

    def _evidence(self, match, field, distance, context_word, context_index,
                  context_weight=1.0, context_sense=None, context_text=''):
        igf = sum(self.resources.idf.get(w, 0.0) for w in match.phrase) / len(match.phrase)
        length = sum(t is not None and t.content for t in field.tokens)
        norm = sqrt(max(1.0, length / 12))
        value = match.points * igf * field.weight * context_weight * distance / norm
        return Evidence(match.phrase, match.points, value, field.sid, field.source,
                        field.relation, field.text, context_word, context_index,
                        context_sense, context_text, 'semantic' if context_sense else 'literal',
                        igf, field.weight, context_weight, distance, norm)

    def _literal_evidence(self, fields, prepared, window, blocked):
        raw = tokenize(prepared.marked.text)
        stream, indices = [], []
        end = 0
        for token, span in zip(prepared.tokens, raw):
            if prepared.marked.text[end:span.start].strip():
                stream.append(None)
                indices.append(None)
            outside = window and abs(token.index - prepared.target.index) > window
            stream.append(None if token.is_target or outside else
                          GlossToken(token.analysis.lemma, token.analysis.content))
            indices.append(token.index)
            end = span.end
        evidence = []
        for field in fields:
            for match in self._matches(tuple(stream), field.tokens, blocked):
                positions = tuple(indices[i] for i in range(match.left_start,
                                                           match.left_start + len(match.phrase)))
                distance = sum(1 / (1 + .25 * abs(i - prepared.target.index))
                               for i in positions) / len(positions)
                e = self._evidence(match, field, distance,
                    ' '.join(prepared.tokens[i].surface for i in positions), positions[0])
                if e.contribution > 0:
                    evidence.append((positions, e))
        # Повторные источники/соседи не умножают один участок исходного текста.
        used, accepted = set(), []
        for positions, e in sorted(evidence, key=lambda x: (-x[1].contribution, x[0], x[1].source_id)):
            if not used.intersection(positions):
                used.update(positions)
                accepted.append(e)
        return accepted

    def _semantic_evidence(self, fields, context, target_index, blocked):
        if not self.semantic_weight:
            return []
        evidence = {}
        for token, senses in context:
            distance = 1 / (1 + .25 * abs(token.index - target_index))
            for sense in senses:
                for cf in self.resources.own[sense.id]:
                    for field in fields:
                        for match in self._matches(cf.tokens, field.tokens, blocked):
                            weight = cf.weight * self.semantic_weight / sqrt(max(1, len(senses)))
                            e = self._evidence(match, field, distance, token.surface,
                                               token.index, weight, sense.id, cf.text)
                            key = (token.index, match.phrase)
                            if e.contribution > 0 and (key not in evidence or
                                                       e.contribution > evidence[key].contribution):
                                evidence[key] = e
        # Не умножаем совпадение числом значений одного слова контекста.
        # Разные слова контекста являются независимыми свидетельствами.
        used_terms, counts, accepted = {}, {}, []
        for (index, phrase), e in sorted(evidence.items(), key=lambda x: (-x[1].contribution, x[0])):
            used = used_terms.setdefault(index, set())
            if not used.intersection(phrase) and counts.get(index, 0) < 3:
                accepted.append(e)
                used.update(phrase)
                counts[index] = counts.get(index, 0) + 1
        return accepted

    def disambiguate(self, marked, window=0):
        p = self.preprocessor.prepare(marked, window, lambda lemma, pos: bool(self._find(lemma, pos)))
        target = p.target.analysis
        senses = self._find(target.lemma, target.wn_pos) if target.wn_pos else ()
        context = tuple((token, self._find(token.analysis.lemma, token.analysis.wn_pos)) for token in p.context)
        candidates = []
        for sense in senses:
            fields = self._fields(sense.id)
            literal = self._literal_evidence(fields, p, window, {target.lemma})
            literal_terms = {word for e in literal for word in e.phrase}
            semantic = self._semantic_evidence(fields, context, p.target.index, {target.lemma} | literal_terms)
            ls, gs = sum(e.contribution for e in literal), sum(e.contribution for e in semantic)
            candidates.append(Candidate(sense, ls + gs, ls, gs,
                                        tuple(sorted(literal + semantic, key=lambda e: -e.contribution))))
        pure_ids = winning_ids(candidates)
        prior_total = 0
        if self.priors and candidates:
            counts = self.priors.for_lemma(target.lemma)
            prior_total = sum(counts.get(c.sense.id, 0) for c in candidates)
            maximum = max(c.score for c in candidates)
            if prior_total and maximum > 0:
                updated = []
                for c in candidates:
                    probability = (counts.get(c.sense.id, 0) + 1) / (prior_total + len(candidates))
                    bonus = self.prior_weight * maximum * probability
                    updated.append(replace(c, score=c.score + bonus, prior_score=bonus,
                                           prior_probability=probability))
                candidates = updated
        candidates.sort(key=lambda c: (-c.score, c.sense.id))
        ids = winning_ids(candidates)
        has_context = any(t.analysis.content for t in p.tokens if not t.is_target and
                          (not window or abs(t.index - p.target.index) <= window))

        def status_for(best_ids):
            if not target.wn_pos:
                return 'unsupported_pos'
            if not senses:
                return 'not_found'
            if len(senses) == 1:
                return 'monosemous'
            if not has_context:
                return 'no_context'
            if not best_ids:
                return 'no_overlap'
            return 'tie' if len(best_ids) > 1 else 'ok'

        status = status_for(ids)
        source = 'abstain'
        if len(ids) == 1:
            source = ('monosemous' if status == 'monosemous' else
                      'hybrid' if any(c.prior_score > 0 for c in candidates) else 'lesk')
        result = Result(p, context, tuple(candidates), ids, status, pure_ids, prior_total,
                        self.algorithm_name, ids, status_for(pure_ids), status, source)
        # Резерв меняет только решение. Баллы, совпадения и исходный ответ
        # гибрида сохраняются: частотный выбор не выдаётся за совпадение Леска.
        if self.fallback and candidates and status in {'no_overlap', 'no_context', 'tie'}:
            choice = select_mfs((c.sense.id for c in candidates),
                                self.priors.for_lemma(target.lemma))
            result = replace(result, best_ids=(choice.synset_id,),
                             status=f'{choice.source}_fallback',
                             decision_source=choice.source, fallback_reason=status,
                             frequency_choice=choice)
        return result
