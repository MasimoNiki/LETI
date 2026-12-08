"""Ввод обычного предложения и выбор конкретного вхождения слова."""

from .target import MarkedText, TargetInputError, parse_marked_text, tokenize


EXIT_WORDS = {"/exit", "/quit", ":q"}


def read_marked_text() -> MarkedText | None:
    """Вернуть выбранное вхождение; None — окончание сеанса.

    input/print вынесены из алгоритма: интерактивный выбор не меняет WSD.
    """
    while True:
        text = input("\nВведите предложение (пустая строка — выход):\n> ")
        if not text.strip() or text.strip().lower() in EXIT_WORDS:
            return None
        if "[[" in text or "]]" in text:
            try:
                return parse_marked_text(text)
            except TargetInputError as exc:
                print(f"Ошибка отметки: {exc}")
                continue
        tokens = tokenize(text)
        if not tokens:
            print("В предложении не найдены слова.")
            continue
        print("Выберите номер слова:")
        print("  ".join(f"{i}) {t.text}" for i, t in enumerate(tokens, 1)))
        while True:
            choice = input("Номер (Enter — другое предложение, /exit — выход): ").strip()
            if choice.lower() in EXIT_WORDS:
                return None
            if not choice:
                break
            try:
                number = int(choice)
            except ValueError:
                print("Введите целый номер из списка.")
                continue
            if not 1 <= number <= len(tokens):
                print(f"Нужен номер от 1 до {len(tokens)}.")
                continue
            token = tokens[number - 1]
            return MarkedText(text, token.text, token.start, token.end)
