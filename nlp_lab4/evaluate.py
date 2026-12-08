"""Оценка собственного WSD на подготовленных записях RuSemCor."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from time import perf_counter

from wsd.lesk import ExtendedLesk
from wsd.resources import Resources
from wsd.priors import SensePriors, DEFAULT_PRIORS_PATH, select_mfs
from wsd.preprocessing import Preprocessor
from wsd.target import MarkedText, tokenize
from wsd.thesaurus import DEFAULT_DB_PATH, Thesaurus


def load_records(path: Path):
    records, ids = [], set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            text, target = row["text"], row["target"]
            start, end = row["target_start"], row["target_end"]
            if not isinstance(start, int) or not isinstance(end, int):
                raise ValueError(f"Строка {line_number}: неверные типы позиций.")
            if not (0 <= start < end <= len(text)) or text[start:end] != target:
                raise ValueError(f"Строка {line_number}: позиции не соответствуют слову.")
            if not any((t.start, t.end) == (start, end) for t in tokenize(text)):
                raise ValueError(f"Строка {line_number}: отметка не охватывает целое слово.")
            if not row.get("gold_synset_id") or not row.get("lemma"):
                raise ValueError(f"Строка {line_number}: нет эталонной метки или леммы.")
            if row["id"] in ids:
                raise ValueError(f"Повтор ID: {row['id']}")
            ids.add(row["id"])
            records.append(row)
    if not records:
        raise ValueError("Датасет пуст.")
    return records


def classification_metrics(rows, prediction_field="prediction"):
    """Macro-F1 по наблюдаемым эталонным классам (лемма, synset ID).

    Отказ/ничья — отсутствие предсказания: ошибка для Accuracy и FN для F1.
    Классы, встреченные только в предсказаниях, в среднее F1 не добавляются.
    """
    gold, predicted, true_positive = Counter(), Counter(), Counter()
    correct = answered = 0
    by_lemma = defaultdict(list)
    for row in rows:
        label = (row["lemma"], row["gold_synset_id"])
        gold[label] += 1
        prediction = row.get(prediction_field) or None
        if prediction is not None:
            answered += 1
            predicted[(row["lemma"], prediction)] += 1
            if prediction == row["gold_synset_id"]:
                correct += 1
                true_positive[label] += 1
        by_lemma[row["lemma"]].append(prediction == row["gold_synset_id"])
    f1 = [2 * true_positive[label] / (gold[label] + predicted[label]) for label in gold]
    total = len(rows)
    return {
        "n": total, "correct": correct, "answered": answered,
        "accuracy": correct / total if total else None,
        "macro_f1": statistics.mean(f1) if f1 else None,
        "mean_lemma_accuracy": statistics.mean(
            statistics.mean(values) for values in by_lemma.values()
        ) if by_lemma else None,
        "coverage": answered / total if total else None,
        "accuracy_on_answered": correct / answered if answered else None,
        "gold_classes": len(gold), "lemmas": len(by_lemma),
    }


def save_reports(output, rows, *, complete, requested, dataset, window, model,
                 startup_seconds, mode, prior_hash):
    output.mkdir(parents=True, exist_ok=True)
    times = sorted(row['seconds'] for row in rows)
    count = len(rows)
    metrics = {
        'complete': complete, 'requested': requested, 'processed': count,
        'dataset': str(dataset), 'dataset_sha256': hashlib.sha256(dataset.read_bytes()).hexdigest(),
        'window': window, 'primary_mode': mode, 'model': model, 'train_priors_sha256': prior_hash,
        'lesk': classification_metrics(rows, 'lesk_prediction'),
        'hybrid': classification_metrics(rows, 'hybrid_prediction'),
        'hybrid_fallback': classification_metrics(rows, 'final_prediction'),
        'min_id_baseline': classification_metrics(rows, 'baseline'),
        'train_mfs_baseline': classification_metrics(rows, 'mfs_baseline'),
        'gold_in_inventory_rate': sum(r['gold_in_inventory'] for r in rows) / count if count else None,
        'gold_reachable_rate': sum(r['gold_reachable'] for r in rows) / count if count else None,
        'statuses': dict(Counter(r['status'] for r in rows)),
        'decision_sources': dict(Counter(r['decision_source'] for r in rows)),
        'fallback_count': sum(r['fallback_used'] for r in rows),
        'fallback_sources': dict(Counter(r['fallback_source'] for r in rows if r['fallback_used'])),
        'fallback_reasons': dict(Counter(r['fallback_original_status'] for r in rows if r['fallback_used'])),
        'runtime_errors': sum(bool(r['error']) for r in rows),
        'hybrid_changed_answers': sum(r['lesk_prediction'] != r['hybrid_prediction'] for r in rows),
        'startup_seconds': startup_seconds,
        'latency_seconds': {
            'mean': statistics.mean(times) if times else None,
            'median': statistics.median(times) if times else None,
            'p95': times[math.ceil(.95 * count) - 1] if times else None,
        },
        'notes': 'Оценщик считает Леск, гибрид и гибрид с резервом за один проход. Метки текущих '
                 'примеров не передаются в WSD. Частоты гибрида и MFS только из train. '
                 'Ничьи, отказы и runtime-error считаются ошибками. '
                 'MFS при равных частотах или неизвестной лемме использует минимальный ID. '
                 'Резерв меняет только неоднозначный/пустой ответ гибрида, не баллы. '
                 'Набор не балансировался; точность не относится ко всему RuSemCor.',
    }
    manifest_path = dataset.with_suffix('.manifest.json')
    metrics['input_manifest'] = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else None
    metrics['evaluation_role'] = (metrics['input_manifest'] or {}).get(
        'evaluation_role', 'user_supplied_dataset')
    (output / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    per_lemma = defaultdict(list)
    for row in rows:
        per_lemma[row['lemma']].append(row)
    with (output / 'per_lemma.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['lemma', 'n', 'lesk_accuracy', 'hybrid_accuracy', 'final_accuracy',
                         'lesk_coverage', 'hybrid_coverage', 'final_coverage'])
        for lemma, cases in sorted(per_lemma.items()):
            a = classification_metrics(cases, 'lesk_prediction')
            b = classification_metrics(cases, 'hybrid_prediction')
            c = classification_metrics(cases, 'final_prediction')
            writer.writerow([lemma, a['n'], a['accuracy'], b['accuracy'], c['accuracy'],
                             a['coverage'], b['coverage'], c['coverage']])
    counts = Counter((r['lemma'], r['gold_synset_id'], r['prediction'] or 'ABSTAIN') for r in rows)
    with (output / 'confusions.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['lemma', 'gold_synset_id', 'prediction', 'count'])
        writer.writerows((*key, value) for key, value in sorted(counts.items()))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/rusemcor/holdout_final.jsonl'))
    parser.add_argument('--db', type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument('--output', type=Path, default=Path('results/local'))
    parser.add_argument('--limit', type=int, default=0, help='0 — все записи файла.')
    parser.add_argument('--window', type=int, default=0, help='0 — полное предложение (по умолчанию).')
    parser.add_argument('--mode', choices=['lesk', 'hybrid', 'hybrid-fallback'], default='lesk',
                        help='Основной ответ в CSV; метрики считаются для всех трёх вариантов.')
    parser.add_argument('--priors', type=Path, default=DEFAULT_PRIORS_PATH)
    parser.add_argument('--neighbor-power', type=float, default=.5)
    parser.add_argument('--no-spellcheck', action='store_true')
    args = parser.parse_args()
    if args.limit < 0 or args.window < 0 or args.neighbor_power < 0:
        parser.error('--limit, --window и --neighbor-power должны быть >= 0')
    records = load_records(args.data)
    if args.limit:
        records = records[:args.limit]
    priors = SensePriors(args.priors)
    overlap = {str(r.get('source', {}).get('DocumentId')) for r in records} & priors.train_documents
    if overlap:
        parser.error(f'В выборке есть {len(overlap)} train-документов. Для независимой оценки используйте holdout_final.jsonl или другую выборку без train-документов.')
    started = perf_counter()
    thesaurus = Thesaurus(args.db)
    preprocessor = Preprocessor(thesaurus, correct_spelling=not args.no_spellcheck)
    resources = Resources(thesaurus, preprocessor, neighbor_power=args.neighbor_power,
                          progress=lambda s: print(s, flush=True))
    algorithm = ExtendedLesk(thesaurus, preprocessor, resources, priors=priors, fallback=True)
    startup_seconds = perf_counter() - started
    print(f'Ресурсы загружены за {startup_seconds:.2f} с. Леск, гибрид, гибрид с резервом и две базовые линии.', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    rows, complete = [], True
    fields = ['id', 'lemma', 'text', 'target', 'gold_synset_id', 'prediction', 'lesk_prediction',
              'hybrid_prediction', 'final_prediction', 'best_ids', 'status', 'decision_source',
              'fallback_used', 'fallback_source', 'fallback_original_status',
              'fallback_train_count', 'fallback_train_total', 'correct', 'baseline', 'mfs_baseline',
              'gold_in_inventory', 'gold_reachable', 'seconds', 'error']
    try:
        with (args.output / 'predictions.csv').open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for i, example in enumerate(records, 1):
                # Ни gold_synset_id, ни gold lemma в алгоритм не передаются.
                marked = MarkedText(example['text'], example['target'],
                                    example['target_start'], example['target_end'])
                started = perf_counter()
                prediction = lesk_prediction = hybrid_prediction = final_prediction = baseline = mfs = None
                best_ids, status, error = (), 'error', ''
                decision_source = 'error'
                fallback_used = False
                fallback_source = fallback_original_status = ''
                fallback_train_count = fallback_train_total = 0
                gold_reachable = False
                try:
                    result = algorithm.disambiguate(marked, args.window)
                    lesk_prediction = result.pure_best_ids[0] if len(result.pure_best_ids) == 1 else None
                    hybrid_prediction = result.hybrid_best_ids[0] if len(result.hybrid_best_ids) == 1 else None
                    final_prediction = result.best_ids[0] if len(result.best_ids) == 1 else None
                    best_ids, status = {
                        'lesk': (result.pure_best_ids, result.lesk_status),
                        'hybrid': (result.hybrid_best_ids, result.hybrid_status),
                        'hybrid-fallback': (result.best_ids, result.status),
                    }[args.mode]
                    prediction = best_ids[0] if len(best_ids) == 1 else None
                    if args.mode == 'hybrid-fallback':
                        decision_source = result.decision_source
                    elif not prediction:
                        decision_source = 'abstain'
                    elif status == 'monosemous':
                        decision_source = 'monosemous'
                    else:
                        decision_source = ('hybrid' if args.mode == 'hybrid' and
                                           any(c.prior_score > 0 for c in result.candidates) else 'lesk')
                    if result.frequency_choice:
                        fallback_used = True
                        fallback_source = result.frequency_choice.source
                        fallback_original_status = result.fallback_reason
                        fallback_train_count = result.frequency_choice.count
                        fallback_train_total = result.frequency_choice.total
                    candidates = [c.sense.id for c in result.candidates]
                    key = lambda sid: int(sid.rsplit('-', 1)[0])
                    baseline = min(candidates, key=key) if candidates else None
                    counts = priors.for_lemma(result.prepared.target.analysis.lemma)
                    base_choice = select_mfs(candidates, counts)
                    mfs = base_choice.synset_id if base_choice else None
                    gold_reachable = example['gold_synset_id'] in candidates
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                seconds = perf_counter() - started
                in_inventory = example['gold_synset_id'] in thesaurus.synsets
                row = {key: example[key] for key in ('id', 'lemma', 'text', 'target', 'gold_synset_id')}
                row.update(prediction=prediction, lesk_prediction=lesk_prediction,
                           hybrid_prediction=hybrid_prediction, final_prediction=final_prediction,
                           best_ids='|'.join(best_ids), status=status, decision_source=decision_source,
                           fallback_used=fallback_used, fallback_source=fallback_source,
                           fallback_original_status=fallback_original_status,
                           fallback_train_count=fallback_train_count, fallback_train_total=fallback_train_total,
                           correct=prediction == example['gold_synset_id'], baseline=baseline, mfs_baseline=mfs,
                           gold_in_inventory=in_inventory, gold_reachable=gold_reachable,
                           seconds=seconds, error=error)
                rows.append(row)
                writer.writerow(row)
                handle.flush()
                if i == 1 or i % 25 == 0 or i == len(records):
                    print(f'{i}/{len(records)}; верно ({args.mode}): {sum(r["correct"] for r in rows)}; '
                          f'последний пример: {seconds:.4f} с', flush=True)
    except KeyboardInterrupt:
        complete = False
        print('\nОстановлено пользователем. Сохраняются частичные результаты.', flush=True)
    finally:
        thesaurus.close()
    metrics = save_reports(args.output, rows, complete=complete, requested=len(records), dataset=args.data,
                           window=args.window, model=algorithm.metadata(), startup_seconds=startup_seconds,
                           mode=args.mode, prior_hash=priors.sha256)
    print(json.dumps({key: metrics[key] for key in ('complete', 'processed', 'lesk', 'hybrid',
          'hybrid_fallback', 'min_id_baseline', 'train_mfs_baseline', 'fallback_count',
          'latency_seconds', 'runtime_errors')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
