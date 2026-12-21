import re
import unicodedata
from functools import lru_cache

import mwparserfromhell
import pymorphy3


BOUNDARY = "|"
WORD_PATTERN = r"[А-Яа-яЁё][А-Яа-яЁё\u0301\u0341]*(?:-[А-Яа-яЁё][А-Яа-яЁё\u0301\u0341]*)*"
morph = pymorphy3.MorphAnalyzer()


def remove_stress(text):
    """Убирает комбинируемые знаки ударения, сохраняя буквы ё и й."""
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", decomposed.replace("\u0301", "").replace("\u0341", ""))


def extract_target(marked_text):
    """Возвращает текст без разметки, отмеченное слово и его исходные границы."""
    if marked_text.count("[[") != 1 or marked_text.count("]]") != 1:
        raise ValueError("Отметьте ровно одно слово: [[слово]]")
    match = re.search(r"\[\[([^\[\]]+)\]\]", marked_text)
    if match is None:
        raise ValueError("Неверная разметка. Используйте [[слово]]")
    target = match.group(1).strip()
    if re.fullmatch(WORD_PATTERN, target) is None:
        raise ValueError("В скобках должно быть одно русское слово")
    before = marked_text[:match.start()]
    after = marked_text[match.end():]
    if (before and re.fullmatch(r"[А-Яа-яЁё-]", before[-1])) or (
        after and re.fullmatch(r"[А-Яа-яЁё-]", after[0])
    ):
        raise ValueError("Отмечайте целое слово, а не его часть")
    text = before + target + after
    start = len(before)
    return text, target, start, start + len(target)


@lru_cache(maxsize=20000)
def lemmatize_word(word):
    """Возвращает начальную форму по первому морфологическому разбору."""
    word = remove_stress(word).strip().lower()
    return morph.parse(word)[0].normal_form if word else ""


def get_lemma_variants(word):
    """Возвращает возможные начальные формы слова без повторов."""
    word = remove_stress(word).strip().lower()
    if not word:
        return []
    return list(dict.fromkeys(parsed.normal_form for parsed in morph.parse(word)))


def prepare_text(text):
    """Лемматизирует слова, заменяя перечислительные обороты границами."""
    text = remove_stress(text)
    text = re.sub(
        r"(?<!\w)и\s+(?:т\s*\.\s*[пд]\s*\.?|тому\s+подобное|так\s+далее)(?!\w)",
        " … ", text, flags=re.IGNORECASE,
    )
    tokens = re.findall(WORD_PATTERN + r"|…", text)
    lemmas = []
    for token in tokens:
        if token[0].isalpha():
            lemmas.append(lemmatize_word(token))
        elif lemmas and lemmas[-1] != BOUNDARY:
            lemmas.append(BOUNDARY)
    if lemmas and lemmas[-1] == BOUNDARY:
        lemmas.pop()
    return lemmas


def render_wikicode(code, unknown):
    """Извлекает текст из викиразметки и записывает неизвестные шаблоны."""
    result = []
    for node in code.nodes:
        if isinstance(node, mwparserfromhell.nodes.Wikilink):
            content = node.text if node.text is not None else node.title
            result.append(render_wikicode(content, unknown))
        elif isinstance(node, mwparserfromhell.nodes.Template):
            name = str(node.name).strip().lower()
            if name in {"=", "действие", "свойство", "соотн.", "выдел"}:
                values = []
                for param in node.params:
                    if str(param.name).strip().isdigit():
                        value = render_wikicode(param.value, unknown).strip()
                        if value and value != "ru":
                            values.append(value)
                # Для сравнения сохраняем смысловые параметры без общих префиксов.
                # {{действие|испарять}} -> испарять, {{свойство|бедный}} -> бедный.
                # Поясняющие параметры тоже сохраняются.
                result.append("; ".join(values))
            elif name in {"итп", "итд"}:
                result.append(" … ")
            elif name == "lang":
                if node.has(2):
                    result.append(render_wikicode(node.get(2).value, unknown))
            elif name in {
                "разг.", "устар.", "п.", "военн.", "воен.", "спец.",
                "помета", "анат.", "техн.", "семантика",
            }:
                result.append(" ")
            elif name == "-":
                result.append(" — ")
            else:
                unknown.add(name)
                result.append(" ")
        elif isinstance(node, mwparserfromhell.nodes.Tag):
            result.append(render_wikicode(node.contents, unknown) if node.contents is not None else " ")
        elif isinstance(node, mwparserfromhell.nodes.HTMLEntity):
            result.append(node.normalize())
        elif isinstance(node, mwparserfromhell.nodes.ExternalLink):
            if node.title is not None:
                result.append(render_wikicode(node.title, unknown))
        elif not isinstance(node, mwparserfromhell.nodes.Comment):
            result.append(str(node))
    return "".join(result)


def extract_definition(raw):
    """Отделяет определение от четырёх начальных и двух конечных полей."""
    if not raw:
        return ""
    prefix = raw.split("~", 4)
    if len(prefix) != 5 or prefix[1] != "ru" or prefix[3] != "ru":
        raise ValueError("Неизвестный формат начала словарной записи")
    suffix = prefix[4].rsplit("~", 2)
    if len(suffix) != 3 or not suffix[1].isdigit() or not suffix[2].isdigit():
        raise ValueError("Неизвестный формат конца словарной записи")
    return suffix[0].strip()


def parse_definition(raw):
    """Возвращает определение, примеры и диагностику неизвестных шаблонов."""
    code = mwparserfromhell.parse(extract_definition(raw))
    definition_parts, examples = [], []
    unknown, unknown_examples = set(), set()
    for node in code.nodes:
        if isinstance(node, mwparserfromhell.nodes.Template):
            if str(node.name).strip().lower() == "пример":
                if node.has(1):
                    example = render_wikicode(node.get(1).value, unknown_examples)
                    example = " ".join(remove_stress(example).split())
                    if example and example not in examples:
                        examples.append(example)
                continue
        definition_parts.append(render_wikicode(mwparserfromhell.parse(str(node)), unknown))
    definition = " ".join(remove_stress("".join(definition_parts)).split()).strip(" ,;:")
    return {
        "definition": definition, "examples": examples,
        "unknown_templates": sorted(unknown),
        "unknown_example_templates": sorted(unknown_examples),
    }
