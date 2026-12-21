"""Пакетная проверка текущего проекта WSD.

python benchmark.py --validate-only
python benchmark.py --split dev
python benchmark.py --split test
python benchmark.py --split diagnostic
python benchmark.py --real
python benchmark.py --split dev --basic
"""
import argparse
import hashlib
import json
import re
import sqlite3
import time
import traceback
from collections import Counter, defaultdict
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def load_cases():
    """Загружает примеры и проверяет разметку и уникальность идентификаторов."""
    cases = [json.loads(line) for line in (ROOT / 'cases.jsonl').read_text(
        encoding='utf-8-sig').splitlines() if line.strip()]
    seen = set()
    for case in cases:
        if case['id'] in seen:
            raise ValueError(f"Повтор ID: {case['id']}")
        seen.add(case['id'])
        matches = list(re.finditer(r'\[\[([^\[\]]+)\]\]', case['text']))
        if len(matches) != 1:
            raise ValueError(f"Неверная разметка: {case['id']}")
        if bool(case['gold_ids']) != (case['kind'] == 'covered'):
            raise ValueError(f"Неверная метка: {case['id']}")
    return cases


def validate_database(cases):
    """Проверяет версию базы, наличие ожидаемых синсетов и исходной леммы."""
    reference = json.loads((ROOT / 'gold_reference.json').read_text(encoding='utf-8'))
    spec = find_spec('wiki_ru_wordnet')
    if spec is None or spec.origin is None:
        raise RuntimeError('Установите wiki-ru-wordnet в окружение проекта.')
    path = Path(spec.origin).parent / 'database' / 'wikiwordnet.db'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != reference['database_sha256']:
        raise ValueError('Хеш базы отличается: сначала нужно перепроверить эталонные метки.')
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
        for case in cases:
            for sid in case['gold_ids']:
                row = db.execute(
                    'SELECT 1 FROM synsets WHERE synset_id=? AND lemma=?',
                    (sid, case['lemma']),
                ).fetchone()
                if row is None:
                    raise ValueError(f"Нет ожидаемого синсета: {case['id']}, {sid}")
    return {'database_sha256': digest, 'wiki_ru_wordnet': version('wiki-ru-wordnet')}


def evaluate_case(case, api):
    """Прогоняет один пример с теми же правилами выбора, что и main()."""
    result = dict(case)
    started = time.perf_counter()
    result.update(top=[], top_ids=[], candidate_ids=[], committed=False)
    try:
        text, target, start, end = api['extract_target'](case['text'])
        candidates, lemmas = api["get_target_synsets"](target)
        result["actual_lemma"] = " / ".join(lemmas)
        result["lemma_variants"] = lemmas
        # _id — поле Synset текущей версии wiki-ru-wordnet, не номер в выводе.
        result['candidate_ids'] = sorted(int(s._id) for s in candidates)
        result['gold_retrieved'] = bool(set(case['gold_ids']) & set(result['candidate_ids']))
        if not candidates:
            result['status'] = 'no_candidates'
        else:
            ranking, context = api['rank_senses'](candidates, text, start, end, extended=api['extended'])
            if not ranking:
                raise ValueError('rank_senses вернула пустой рейтинг при непустых кандидатах')
            decision, winners = api['choose_sense'](ranking)
            best = max(item['score'] for item in ranking)
            result['best_score'] = best
            result['top_ids'] = [int(item['synset']._id) for item in winners]
            result['context_words'] = [item['word'] for item in context]
            for item in sorted(ranking, key=lambda x: x['score'], reverse=True)[:5]:
                synset = item['synset']
                result['top'].append({
                    'id': int(synset._id), 'score': item['score'],
                    'words': api['get_words'](synset),
                    'definitions': [api['parse_definition'](raw)['definition']
                                    for raw in api['get_definitions'](synset)],
                    'matches': list(item['contributions'].most_common(5)),
                    'details': item['details'],
                })
            if decision == 'selected':
                if case['kind'] == 'real':
                    result['status'] = 'selected'
                else:
                    result['status'] = 'correct' if result['top_ids'][0] in case['gold_ids'] else 'wrong'
            else:
                result['status'] = decision
            result['committed'] = decision == 'selected'
            result['gold_details'] = []
            for synset in candidates:
                if int(synset._id) in case['gold_ids']:
                    glosses, unknown = api['get_extended_glosses'](synset, extended=api['extended'])
                    result['gold_details'].append({
                        'id': int(synset._id), 'usable_glosses': len(glosses),
                        'unknown_templates': unknown,
                    })
            if case['gold_ids'] and not result['gold_retrieved']:
                result['prediction_status'] = result['status']
                result['status'] = 'gold_not_retrieved'
        if case['kind'] == 'missing_gold':
            result['prediction_status'] = result['status']
            result['status'] = 'missing_gold'
    except Exception:
        result['status'] = 'error'
        result['committed'] = False
        result['error'] = traceback.format_exc()
    result['seconds'] = round(time.perf_counter() - started, 4)
    return result


def metrics(rows):
    """Считает строгую точность: ничья, отказ и исключение не считаются успехом."""
    covered = [r for r in rows if r['kind'] == 'covered']
    counts = Counter(r['status'] for r in covered)
    correct = counts['correct']
    answered = sum(bool(r.get('committed')) for r in covered)
    return {
        'covered_cases': len(covered), 'status_counts': dict(counts),
        'accuracy': correct / len(covered) if covered else None,
        'answer_coverage': answered / len(covered) if covered else None,
        'accuracy_among_answered': correct / answered if answered else None,
        'gold_candidate_recall': sum(bool(r.get('gold_retrieved')) for r in covered)
                                 / len(covered) if covered else None,
        'total_seconds': round(sum(r['seconds'] for r in rows), 3),
        'diagnostic_cases': sum(r['kind'] == 'missing_gold' for r in rows),
        'diagnostic_false_commitments': sum(
            r['kind'] == 'missing_gold' and bool(r.get('committed')) for r in rows),
    }


def pct(number):
    return '—' if number is None else f'{100 * number:.1f}%'


def write_reports(rows, metadata, split):
    """Сохраняет машинный результат и читаемый отчёт с разборами ошибок."""
    summary = metrics(rows)
    by_word = defaultdict(list)
    by_sense = defaultdict(list)
    for row in rows:
        if row['kind'] == 'covered':
            by_word[row['lemma']].append(row)
            by_sense[(row['lemma'], row['sense'])].append(row)
    summary['macro_accuracy_by_word'] = (
        sum(metrics(group)['accuracy'] for group in by_word.values()) / len(by_word)
        if by_word else None)
    summary['macro_accuracy_by_sense'] = (
        sum(metrics(group)['accuracy'] for group in by_sense.values()) / len(by_sense)
        if by_sense else None)
    lines = [f'# Результаты WSD: {split}', '',
             f"Примеров с эталоном: {summary['covered_cases']}",
             f"Строгая точность: **{pct(summary['accuracy'])}**",
             f"Доля однозначных положительных ответов: {pct(summary['answer_coverage'])}",
             f"Точность среди таких ответов: {pct(summary['accuracy_among_answered'])}",
             f"Эталон присутствует среди кандидатов: {pct(summary['gold_candidate_recall'])}",
             f"Макроточность по значениям: {pct(summary['macro_accuracy_by_sense'])}",
             f"Диагностических случаев без эталона: {summary['diagnostic_cases']}; однозначных решений в них: {summary['diagnostic_false_commitments']}",
             f"Время обработки: {summary['total_seconds']} с (без первоначального импорта модулей)",
             '', 'Статусы: ' + json.dumps(summary['status_counts'], ensure_ascii=False), '',
             '| Слово | Примеров | Верно | Ошибочный выбор | Ничья | Нулевой балл |',
             '|---|---:|---:|---:|---:|---:|']
    for word, group in sorted(by_word.items()):
        c = Counter(r['status'] for r in group)
        lines.append(f"| {word} | {len(group)} | {c['correct']} | {c['wrong']} | {c['tie']} | {c['zero']} |")
    lines += ['', '## Ошибки, отказы и диагностика', '']
    for row in rows:
        if row['status'] == 'correct':
            continue
        lines += [f"### {row['id']}: {row['status']}", '', row['text'], '',
                  f"Ожидалось: {row['sense']}; ID: {row['gold_ids']}",
                  f"Полученная лемма: {row.get('actual_lemma', 'ошибка')}",
                  f"Кандидаты: {row['candidate_ids']}",
                  f"Контекст: {row.get('context_words', [])}",
                  f"Данные эталонных кандидатов: {row.get('gold_details', [])}", '']
        for candidate in row['top'][:3]:
            lines += [f"- ID {candidate['id']}, балл {candidate['score']}: "
                      + ' / '.join(candidate['definitions']),
                      '  Совпадения: ' + repr(candidate['matches'])]
        if row.get('error'):
            lines += ['```text', row['error'], '```']
        lines.append('')
    lines += ['## Границы интерпретации', '',
              'Это авторский диагностический набор. Изменения подбираются по dev; test используется после фиксации версии. '
              'Ничьи не разрешаются порядком синсетов. missing_gold исключён из точности и показан отдельно. '
              'Совпадения и пары исходных определений возвращаются текущим rank_senses; JSON содержит до трёх объяснений на кандидата.']
    (ROOT / f'benchmark_{split}.md').write_text('\n'.join(lines), encoding='utf-8')
    (ROOT / f'benchmark_{split}.json').write_text(json.dumps({
        'metadata': metadata, 'summary': summary, 'cases': rows,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n' + '\n'.join(lines[:14]))
    print(f'\nОтчёты: benchmark_{split}.md и benchmark_{split}.json')



# Корпус фиксирован конкретной ревизией; результаты модели не участвуют в выборке.
CORPUS_URL = (
    'https://raw.githubusercontent.com/nlpub/russe-wsi-kit/'
    'a5e7334fb75c33144717ed2b711bbb3be68ffdb5/data/main/bts-rnc/train.csv'
)
CORPUS_SHA256 = '4843084e9f04217dcfb445159b5986acf5539a2ff58c3f5939d1d8827c314087'


def load_real_cases(seed=42):
    """Выбирает 10 случайных лемм по 10 контекстов до запуска модели."""
    import csv
    import io
    import random
    import urllib.request

    from preprocessing import WORD_PATTERN

    path = ROOT / 'bts_rnc_train.tsv'
    if not path.exists():
        print('Загрузка открытой части RUSSE 2018 bts-rnc...', flush=True)
        request = urllib.request.Request(CORPUS_URL, headers={'User-Agent': 'WSD-course-project'})
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != CORPUS_SHA256:
            raise ValueError('Хеш загруженного корпуса не совпал с зафиксированной версией')
        path.write_bytes(raw)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CORPUS_SHA256:
        raise ValueError('bts_rnc_train.tsv отличается от исходной версии корпуса')
    source_rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig')),
                                      delimiter='\t', quoting=csv.QUOTE_NONE))
    by_word = defaultdict(list)
    invalid_spans = 0
    for row in source_rows:
        # В исходном корпусе возможны несколько вхождений: отмечаем первое.
        try:
            start, end = map(int, row['positions'].split(',')[0].split('-'))
            target = row['context'][start:end]
            valid = 0 <= start < end <= len(row['context']) and re.fullmatch(WORD_PATTERN, target)
            if start and re.fullmatch(r'[А-Яа-яЁё-]', row['context'][start - 1]):
                valid = False
            if end < len(row['context']) and re.fullmatch(r'[А-Яа-яЁё-]', row['context'][end]):
                valid = False
        except (ValueError, IndexError):
            valid = False
        if not valid:
            invalid_spans += 1
            continue
        if not row['gold_sense_id'].strip():
            raise ValueError('В выбранном исходном разделе отсутствует эталонная метка')
        marked = row['context'][:start] + '[[' + target + ']]' + row['context'][end:]
        by_word[row['word']].append({
            'id': f"rnc_{row['word']}_{row['context_id']}",
            'lemma': row['word'], 'sense': row['gold_sense_id'],
            'gold_ids': [], 'text': marked, 'split': 'real', 'kind': 'real',
            'source_context_id': row['context_id'], 'source_positions': row['positions'],
            'source_context': row['context'],
        })
    eligible = sorted(word for word, items in by_word.items() if len(items) >= 10)
    if len(eligible) < 10:
        raise ValueError('Недостаточно лемм с десятью корректно размеченными контекстами')
    rng = random.Random(seed)
    selected_words = sorted(rng.sample(eligible, 10))
    cases = []
    for word in selected_words:
        cases.extend(sorted(rng.sample(by_word[word], 10), key=lambda item: item['id']))
    return cases, {
        'source_url': CORPUS_URL, 'source_sha256': CORPUS_SHA256,
        'source_rows': len(source_rows), 'invalid_source_spans': invalid_spans,
        'sampling_seed': seed, 'selected_words': selected_words,
        'sampling': '10 лемм по 10 контекстов; отбор до предсказаний; первое вхождение',
    }


def adjusted_rand_index(gold, predicted):
    """Считает ARI по размерам пересечений кластеров без сопоставления ID."""
    if len(gold) != len(predicted):
        raise ValueError('Длины двух разметок должны совпадать')
    n = len(gold)
    if n < 2:
        return None

    def pairs(count):
        return count * (count - 1) // 2

    joint = Counter(zip(gold, predicted))
    gold_sizes = Counter(gold)
    predicted_sizes = Counter(predicted)
    intersections = sum(pairs(count) for count in joint.values())
    gold_pairs = sum(pairs(count) for count in gold_sizes.values())
    predicted_pairs = sum(pairs(count) for count in predicted_sizes.values())
    expected = gold_pairs * predicted_pairs / pairs(n)
    denominator = (gold_pairs + predicted_pairs) / 2 - expected
    if denominator == 0:
        return 1.0
    return (intersections - expected) / denominator


def write_real_reports(rows, metadata, suffix):
    """Выводит покрытие и ARI; ID БТС не сравниваются с ID wiki-ru-wordnet."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['lemma']].append(row)
    per_word = []
    for word, group in sorted(groups.items()):
        gold = [row['sense'] for row in group]
        # Каждый отказ — отдельный кластер, а не единая ложная группа значений.
        predicted = [f"synset:{row['top_ids'][0]}" if row.get('committed')
                     else f"abstain:{row['id']}" for row in group]
        answered = [row for row in group if row.get('committed')]
        ari_answered = adjusted_rand_index(
            [row['sense'] for row in answered],
            [row['top_ids'][0] for row in answered],
        )
        per_word.append({
            'word': word, 'count': len(group), 'gold_classes': len(set(gold)),
            'answered': len(answered), 'ari_all': adjusted_rand_index(gold, predicted),
            'ari_answered': ari_answered,
        })
    informative = [item['ari_all'] for item in per_word if item['gold_classes'] > 1]
    summary = {
        'cases': len(rows), 'statuses': dict(Counter(row['status'] for row in rows)),
        'answer_coverage': sum(bool(row.get('committed')) for row in rows) / len(rows),
        'macro_ari_all': sum(item['ari_all'] for item in per_word) / len(per_word),
        'macro_ari_multiple_gold_classes': sum(informative) / len(informative) if informative else None,
        'words_with_multiple_gold_classes': len(informative),
        'seconds': round(sum(row['seconds'] for row in rows), 3), 'per_word': per_word,
    }
    lines = ['# Проверка на реальных контекстах RUSSE 2018 bts-rnc', '',
             f"Контекстов: {len(rows)}; seed: {metadata['sampling_seed']}",
             f"Покрытие однозначными ответами: {pct(summary['answer_coverage'])}",
             f"Средний ARI по леммам: {summary['macro_ari_all']:.4f}",
             f"Лемм с несколькими исходными значениями в выборке: {len(informative)}",
             f"Средний ARI для этих лемм: {summary['macro_ari_multiple_gold_classes']}",
             'Статусы: ' + json.dumps(summary['statuses'], ensure_ascii=False), '',
             '**ARI не является процентом правильного выбора значения.** Он оценивает согласованность группировки контекстов.',
             'Метки БТС и ID wiki-ru-wordnet напрямую не сопоставлены. Отказы учитываются как отдельные одиночные кластеры.',
             'ARI среди ответов может быть оптимистичен при низком покрытии; показывается только вместе с покрытием.', '',
             '| Лемма | Контекстов | Исходных значений | Ответов | ARI все | ARI среди ответов |',
             '|---|---:|---:|---:|---:|---:|']
    for item in per_word:
        value = '—' if item['ari_answered'] is None else f"{item['ari_answered']:.4f}"
        lines.append(f"| {item['word']} | {item['count']} | {item['gold_classes']} | {item['answered']} | {item['ari_all']:.4f} | {value} |")
    lines += ['', '## Источник и выборка', '', metadata['source_url'], '',
              f"SHA-256: {metadata['source_sha256']}",
              f"Исходных строк: {metadata['source_rows']}; исключено технически неверных границ: {metadata['invalid_source_spans']}.",
              'Фильтрации по наличию слов в тезаурусе или правильности ответа нет. Тексты не переписывались.', '',
              '## Предсказания', '']
    for row in rows:
        lines += [f"### {row['id']}: {row['status']}", '', row['text'], '',
                  f"Исходная метка БТС: {row['sense']}; ID лидеров wiki-ru-wordnet: {row['top_ids']}",
                  f"Возможные леммы: {row.get('lemma_variants', [])}", '']
        for candidate in row['top'][:2]:
            lines += [f"- ID {candidate['id']}, балл {candidate['score']}: " + ' / '.join(candidate['definitions']),
                      '  Совпадения: ' + repr(candidate['matches'])]
        if row.get('error'):
            lines += ['```text', row['error'], '```']
        lines.append('')
    (ROOT / f'benchmark_{suffix}.md').write_text('\n'.join(lines), encoding='utf-8')
    (ROOT / f'benchmark_{suffix}.json').write_text(json.dumps({
        'metadata': metadata, 'summary': summary, 'cases': rows,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n' + '\n'.join(lines[:9]))
    print(f'\nОтчёты: benchmark_{suffix}.md и benchmark_{suffix}.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['dev', 'test', 'all', 'diagnostic'], default='dev')
    parser.add_argument('--basic', action='store_true', help='без расширения определений')
    parser.add_argument('--real', action='store_true', help='100 реальных контекстов RUSSE 2018 bts-rnc')
    parser.add_argument('--seed', type=int, default=42, help='seed фиксированной выборки реальных контекстов')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if args.real:
        cases, metadata = load_real_cases(args.seed)
        metadata.update(validate_database([]))
    else:
        cases = load_cases()
        metadata = validate_database(cases)
        metadata['dataset_sha256'] = hashlib.sha256((ROOT / 'cases.jsonl').read_bytes()).hexdigest()
    if args.validate_only:
        print(f'Проверено {len(cases)} примеров. Формат и версия базы согласованы.')
        return

    from preprocessing import extract_target, parse_definition
    from thesaurus import get_words, get_definitions
    from lesk import rank_senses, get_extended_glosses, get_target_synsets, choose_sense
    api = dict(extract_target=extract_target, parse_definition=parse_definition,
               get_words=get_words, get_definitions=get_definitions,
               rank_senses=rank_senses, get_extended_glosses=get_extended_glosses,
               get_target_synsets=get_target_synsets, choose_sense=choose_sense,
               extended=not args.basic)
    metadata['mode'] = 'basic' if args.basic else 'extended'
    metadata['code_sha256'] = {}
    for name in ['main.py', 'preprocessing.py', 'thesaurus.py', 'lesk.py', 'benchmark.py']:
        p = ROOT / name
        metadata['code_sha256'][name] = hashlib.sha256(p.read_bytes()).hexdigest()
    for package in ['pymorphy3', 'mwparserfromhell', 'pymorphy3-dicts-ru']:
        metadata[package] = version(package)
    selected = cases if args.real else [c for c in cases if args.split == 'all' or c['split'] == args.split]
    rows = []
    for i, case in enumerate(selected, 1):
        row = evaluate_case(case, api)
        rows.append(row)
        print(f"[{i}/{len(selected)}] {case['id']} {case['lemma']}: {row['status']}", flush=True)
    suffix = ('real' if args.real else args.split) + ('_basic' if args.basic else '')
    if args.real:
        write_real_reports(rows, metadata, suffix)
    else:
        write_reports(rows, metadata, suffix)


if __name__ == '__main__':
    main()
