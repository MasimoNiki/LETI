"""Краткие этапы для защиты, полный след и обычный вывод одного расчёта."""
from .lesk import Result

STATUS_NAMES = {
    'ok': 'Выбрано значение с максимальным баллом.',
    'monosemous': 'В тезаурусе найдено единственное значение этой части речи.',
    'tie': 'Однозначный выбор не сделан: максимальные баллы равны.',
    'no_overlap': 'Совпадений нет: оснований для выбора значения недостаточно.',
    'no_context': 'В выбранном окне нет содержательных слов для сравнения.',
    'not_found': 'Значения выбранной леммы в тезаурусе не найдены.',
    'unsupported_pos': 'Часть речи выбранного слова не поддерживается нашим RuWordNet.',
    'mfs_fallback': 'Использован резерв: самое частое значение среди кандидатов по train.',
    'min_id_fallback': 'Использован резерв: минимальный ID; частот этих кандидатов в train нет.',
}
SOURCES = {'title': 'название', 'definition': 'определение', 'synonym': 'лексема'}
RELATIONS = {'own': 'свой синсет', 'hyper': 'гипероним', 'hypo': 'гипоним'}


def _evidence_line(e):
    channel = 'контекст' if e.channel == 'literal' else 'описание слова'
    return (f'    +{e.contribution:.5f}: «{" ".join(e.phrase)}»; {channel} '
            f'«{e.context_word}» → {RELATIONS[e.relation]}, '
            f'{SOURCES[e.source]} [{e.source_id}]')


def render_result(result: Result, thesaurus, preprocessor, verbose=0):
    p = result.prepared
    lines = [f'Предложение: {p.marked.text}',
             f'Слово: {p.target.surface} -> {p.target.analysis.lemma}']
    corrected = [f'{t.surface} → {t.analysis.correction}' for t in p.tokens
                 if t.analysis.correction]
    if corrected:
        lines.append('Исправления неизвестных слов: ' + '; '.join(corrected))
    if result.algorithm.endswith('fallback'):
        lines.append('Режим: гибрид с частотным резервом при отказе.')
    elif result.algorithm.endswith('hybrid'):
        lines.append('Режим: расширенный Леск + частоты из train (гибрид).')
    if verbose:
        lines.extend([
            '\n[1] Подготовка текста',
            'Контекст (леммы): ' + (', '.join(t.analysis.lemma for t in p.context) or 'пустой'),
        ])
        if verbose >= 2:
            for t in p.tokens:
                lines.append(f'  #{t.index + 1} {t.surface} → {t.analysis.lemma}; '
                             f'POS={t.analysis.pos}; {t.reason}')
        lines.extend([
            '\n[2] Поиск значений',
            f'Кандидатов для целевого слова: {len(result.candidates)}.',
            'Слова контекста: ' + ('; '.join(
                f'{t.analysis.lemma}: {len(senses)}' for t, senses in result.context_senses
            ) or 'нет'),
            '\n[3] Расширение описаний',
            'Название, лексемы, определение; один шаг к гиперонимам и гипонимам.',
            'Совпадения n²; IDF по тезаурусу; веса источников и расстояния до слова.',
            '\n[4] Рейтинг: ID | итог | контекст | описания | частота',
        ])
        for c in result.candidates:
            lines.append(f'  {c.sense.id}: {c.score:.5f} | {c.literal_score:.5f} | '
                         f'{c.semantic_score:.5f} | {c.prior_score:.5f} — {c.sense.title}')
        if result.prior_total:
            lines.append(f'Наблюдений этой леммы в train: {result.prior_total}. '
                         'Добавка к баллу не применяется при нулевом максимуме Леска; резерв — отдельное решение.')
        lines.append('\n[5] Основные совпадения')
        if result.fallback_reason:
            lines.append('  Контекстный метод: ' + STATUS_NAMES[result.fallback_reason])
            lines.append('  Резервный выбор не добавляет совпадений и не изменяет баллы.')
        shown = result.candidates if verbose >= 2 else tuple(
            c for c in result.candidates if c.sense.id in result.best_ids)
        if not result.best_ids and verbose < 2:
            lines.append('  Нет совпадений, достаточных для однозначного выбора.')
        for c in shown:
            if verbose >= 2:
                lines.append(f'  [{c.sense.id}] {c.sense.title}')
            for e in c.evidence if verbose >= 2 else c.evidence[:3]:
                lines.append(_evidence_line(e))
                if verbose >= 2:
                    lines.append(f'      Источник: {e.source_text}')
                    if e.channel == 'semantic':
                        lines.append(f'      Сравниваемое описание [{e.context_source_id}]: {e.context_text}')
                    lines.append(f'      {e.points} × IDF {e.idf_weight:.5f} × '
                                 f'источник {e.field_weight:.5f} × канал {e.context_weight:.5f} × '
                                 f'расстояние {e.distance_weight:.5f} / длина {e.length_norm:.5f}')
            if verbose >= 2 and not c.evidence:
                lines.append('    Совпадений нет.')
    lines.extend(['\n[6] Результат' if verbose else '\nРезультат', STATUS_NAMES[result.status]])
    if result.frequency_choice:
        choice = result.frequency_choice
        lines.append('Причина перехода к резерву: ' + STATUS_NAMES[result.fallback_reason])
        lines.append(f'Частота выбранного значения: {choice.count} из {choice.total} '
                     'train-наблюдений среди найденных кандидатов.')
        if len(choice.tied_ids) > 1:
            lines.append('При равной частоте выбран минимальный числовой synset ID.')
        lines.append('Это предположение без однозначного контекстного выбора; нужный смысл может отсутствовать в базе.')
    if result.status == 'no_overlap':
        lines.append('Это также возможно, если нужный смысл отсутствует в базе.')
    for c in result.candidates:
        if c.sense.id not in result.best_ids:
            continue
        s = c.sense
        lines.extend([f'\n[{s.id}] {s.title}',
                      f'Определение: {s.definition or "отсутствует в базе"}',
                      f'Балл гибрида до резерва: {c.score:.5f} (не вероятность; резерв его не повышает)'
                      if result.frequency_choice else f'Балл: {c.score:.5f} (не вероятность)'])
        synonyms = thesaurus.get_synonyms(s.id, exclude=p.target.analysis.lemma)
        single = tuple(w for w in synonyms if len(w.split()) == 1)
        expressions = tuple(w for w in synonyms if len(w.split()) > 1)
        lines.append('Синонимы (отдельные слова): ' + (', '.join(single) or 'в синсете отсутствуют'))
        if expressions:
            lines.append('Выражения из того же синсета: ' + '; '.join(expressions))
        for label, relatives in [('Гиперонимы', thesaurus.get_hypernyms(s.id)),
                                 ('Гипонимы', thesaurus.get_hyponyms(s.id))]:
            lines.append(label + ': ' + ('; '.join(f'{r.title} [{r.id}]' for r in relatives) or 'отсутствуют'))
    return '\n'.join(lines) + '\n'
