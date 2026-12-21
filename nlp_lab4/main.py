import argparse

from lesk import choose_sense, get_target_synsets, rank_senses
from preprocessing import extract_target, parse_definition
from thesaurus import get_definitions, get_hypernyms, get_hyponyms, get_synset_id, get_words


def print_definitions(synset):
    """Печатает уникальные очищенные определения синсета."""
    seen = set()
    for raw in get_definitions(synset):
        definition = parse_definition(raw)["definition"]
        if definition and definition not in seen:
            print("Определение:", definition)
            seen.add(definition)
    if not seen:
        print("Определение: нет доступного текста")


def print_details(result):
    """Объясняет три наиболее весомых сравнения кандидата."""
    print(f"\nКандидат ID {get_synset_id(result['synset'])}:", ", ".join(get_words(result["synset"])))
    print("Общий балл:", result["score"])
    if not result["details"]:
        print("Полезных совпадений нет.")
    for detail in result["details"]:
        print("\nСлово контекста:", detail["context_word"])
        print(f"Описание кандидата [{detail['target_relation']}, ID {detail['target_source_id']}]:",
              detail["target_text"])
        print(f"Описание контекста [{detail['context_relation']}, ID {detail['context_source_id']}]:",
              detail["context_text"])
        print("Совпадения:", detail["matches"])
        print("Баллы за пару:", detail["score"])


def main():
    parser = argparse.ArgumentParser(description="Снятие лексической неоднозначности алгоритмом Леска")
    parser.add_argument("--basic", action="store_true", help="сравнивать только собственные определения")
    args = parser.parse_args()
    try:
        marked_text = input("Введите предложение, отметив одно слово как [[слово]]: ").strip()
        text, target, start, end = extract_target(marked_text)
    except (EOFError, KeyboardInterrupt):
        print("\nВвод завершён.")
        return
    except ValueError as error:
        print("Ошибка:", error)
        return

    synsets, lemmas = get_target_synsets(target)
    print("\nРежим:", "без расширения" if args.basic else "расширенный Леск")
    print("Предложение:", text)
    print("Выбранное слово:", target)
    print("Возможные начальные формы:", ", ".join(lemmas))
    if not synsets:
        print("Для возможных начальных форм значения в базе не найдены.")
        return

    ranking, context = rank_senses(synsets, text, start, end, extended=not args.basic)
    print("\nИспользованные слова контекста:")
    print(", ".join(item["word"] for item in context) or "нет")
    print("\nРЕЙТИНГ ЗНАЧЕНИЙ")
    for number, result in enumerate(ranking, start=1):
        candidate = result["synset"]
        print(f"\n{number}. ID: {get_synset_id(candidate)}. Балл: {result['score']}")
        print("Состав синсета:", ", ".join(get_words(candidate)))
        print_definitions(candidate)
        print("Подготовленных описаний:", result["gloss_count"])
        if result["unknown_templates"]:
            print("Пропущенные шаблоны в описаниях:", ", ".join(result["unknown_templates"]))
        if result["contributions"]:
            print("Основные совпадения:")
            for fragment, points in result["contributions"].most_common(5):
                print(f" - {fragment}: суммарно {points}")

    print("\nПОДРОБНОСТИ ДЛЯ ЛИДИРУЮЩИХ КАНДИДАТОВ")
    print("Показаны до трёх сравнений для каждого из первых двух кандидатов.")
    for result in ranking[:2]:
        print_details(result)

    status, winners = choose_sense(ranking)
    if status == "zero":
        print("\nНедостаточно совпадений для выбора значения.")
        return
    if status == "tie":
        print("\nНесколько значений получили одинаковый максимальный балл.")
        print("ID лидеров:", ", ".join(str(get_synset_id(item["synset"])) for item in winners))
        print("Однозначно выбрать значение не удалось.")
        return

    selected = winners[0]["synset"]
    print("\nВЫБРАННОЕ ЗНАЧЕНИЕ")
    print("ID:", get_synset_id(selected))
    print("Балл:", winners[0]["score"])
    print_definitions(selected)
    synonyms = [word for word in get_words(selected) if word.lower() not in lemmas]
    print("\nСинонимы:", ", ".join(synonyms) or "нет в базе")
    for title, related in [("Гиперонимы", get_hypernyms(selected)),
                           ("Гипонимы", get_hyponyms(selected))]:
        print(f"\n{title}:")
        if not related:
            print(" - нет в базе")
        for synset in related:
            print(f" - ID {get_synset_id(synset)}:", ", ".join(get_words(synset)))


if __name__ == "__main__":
    main()
