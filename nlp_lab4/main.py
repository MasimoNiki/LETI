"""WSD: интерактивный ввод, краткая защита (-v), полный след (-vv/JSON)."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
from time import perf_counter

from wsd.console import read_marked_text
from wsd.lesk import ExtendedLesk
from wsd.preprocessing import Preprocessor
from wsd.priors import SensePriors, DEFAULT_PRIORS_PATH
from wsd.reporting import render_result
from wsd.resources import Resources
from wsd.target import TargetInputError, parse_marked_text
from wsd.thesaurus import DEFAULT_DB_PATH, Thesaurus

DEMO_TEXT = 'Я буду сдавать лабораторные работы вовремя и получу хорошую [[оценку]] за экзамен.'


def numbered_path(path, number):
    return path if number is None else path.with_name(f'{path.stem}_{number:03d}{path.suffix}')


def run_once(marked, algorithm, args, number=None):
    started = perf_counter()
    result = algorithm.disambiguate(marked, args.window)
    seconds = perf_counter() - started
    report = render_result(result, algorithm.thesaurus, algorithm.preprocessor, args.verbose)
    if args.verbose:
        report += f'\nВремя разбора и WSD: {seconds:.4f} с (загрузка ресурсов отдельно).\n'
    print(report, end='')
    if args.report:
        path = numbered_path(args.report, number)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report, encoding='utf-8')
    if args.trace_json:
        path = numbered_path(args.trace_json, number)
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptions = {c.sense.id: [asdict(f) for f in algorithm._fields(c.sense.id)]
                        for c in result.candidates}
        trace = {'model': algorithm.metadata(), 'window': args.window,
                 'inference_seconds': seconds, 'expanded_target_fields': descriptions,
                 'result': asdict(result)}
        path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--text', help='Предложение с одним словом в [[скобках]].')
    group.add_argument('--interactive', action='store_true', help='Выбор слова по номеру или [[слово]].')
    parser.add_argument('-v', '--verbose', action='count', default=0, help='-v: ключевые этапы; -vv: все зачтённые совпадения.')
    parser.add_argument('--db', type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument('--window', type=int, default=0, help='Слов слева и справа; 0 — всё предложение (по умолчанию).')
    parser.add_argument('--mode', choices=['lesk', 'hybrid', 'hybrid-fallback'], default='lesk',
                        help='lesk: только Леск; hybrid: с частотной добавкой; hybrid-fallback: ещё и резерв при отказе.')
    parser.add_argument('--priors', type=Path, default=DEFAULT_PRIORS_PATH)
    parser.add_argument('--no-spellcheck', action='store_true', help='Отключить ограниченное исправление неизвестных слов.')
    parser.add_argument('--neighbor-power', type=float, default=0.5, help='Нормализация числа соседей: 0.5; 0 — отключить.')
    parser.add_argument('--report', type=Path, help='Сохранить вывод в UTF-8 TXT.')
    parser.add_argument('--trace-json', type=Path, help='Сохранить поля описаний и вклад каждого совпадения.')
    args = parser.parse_args()
    if args.window < 0:
        parser.error('--window должен быть >= 0')
    marked = None
    if not args.interactive:
        try:
            marked = parse_marked_text(args.text if args.text is not None else DEMO_TEXT)
        except TargetInputError as exc:
            parser.error(str(exc))
    try:
        started = perf_counter()
        thesaurus = Thesaurus(args.db)
        preprocessor = Preprocessor(thesaurus, correct_spelling=not args.no_spellcheck)
        resources = Resources(thesaurus, preprocessor, progress=lambda s: print(s, flush=True),
                              neighbor_power=args.neighbor_power)
        priors = SensePriors(args.priors) if args.mode != 'lesk' else None
        algorithm = ExtendedLesk(thesaurus, preprocessor, resources, priors=priors,
                                 fallback=args.mode == 'hybrid-fallback')
        if args.verbose:
            print(f'Ресурсы загружены за {perf_counter() - started:.2f} с.\n')
        if args.interactive:
            print('Введите предложение и выберите слово. Поддерживается [[слово]].')
            print('Выход: пустая строка или /exit.')
            number = 0
            while True:
                try:
                    marked = read_marked_text()
                except (EOFError, KeyboardInterrupt):
                    print('\nСеанс завершён.')
                    break
                if marked is None:
                    break
                number += 1
                run_once(marked, algorithm, args, number)
        else:
            run_once(marked, algorithm, args)
    except (OSError, sqlite3.Error, ValueError) as exc:
        parser.exit(2, f'Ошибка: {exc}\n')


if __name__ == '__main__':
    main()
