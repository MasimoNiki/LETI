import re
from collections import Counter

from preprocessing import BOUNDARY, WORD_PATTERN, get_lemma_variants, parse_definition, prepare_text
from thesaurus import get_definitions, get_hypernyms, get_hyponyms, get_synset_id, get_synsets


STOP_WORDS = {
    "я", "ты", "он", "она", "оно", "мы", "вы", "они",
    "мой", "твой", "свой", "наш", "ваш",
    "в", "на", "с", "из", "к", "по", "о", "об",
    "у", "от", "до", "за", "для", "при", "без",
    "и", "или", "а", "но", "что", "чтобы", "как",
    "это", "этот", "тот", "такой", "же", "бы", "не",
    "быть", "также", "что-либо",
}


def collect_synsets(lemmas):
    """Объединяет кандидатов разных лемм по словарному ID."""
    found = {}
    for lemma in lemmas:
        for synset in get_synsets(lemma):
            found[get_synset_id(synset)] = synset
    return [found[sid] for sid in sorted(found)]


def get_target_synsets(word):
    """Возвращает значения всех возможных лемм целевого слова."""
    lemmas = get_lemma_variants(word)
    return collect_synsets(lemmas), lemmas


def get_context_synsets(text, start, end):
    """Находит значения слов контекста, исключая отмеченное вхождение."""
    context = []
    for match in re.finditer(WORD_PATTERN, text):
        if match.start() < end and match.end() > start:
            continue
        lemmas = [lemma for lemma in get_lemma_variants(match.group()) if lemma not in STOP_WORDS]
        synsets = collect_synsets(lemmas)
        if synsets:
            context.append({
                "word": match.group(), "lemmas": lemmas, "synsets": synsets,
                "start": match.start(), "end": match.end(),
            })
    return context


def get_extended_glosses(synset, extended=True):
    """Готовит уникальные определения значения и, при расширении, его соседей."""
    groups = {"само значение": [synset]}
    if extended:
        groups["гипероним"] = get_hypernyms(synset)
        groups["гипоним"] = get_hyponyms(synset)
    glosses, seen_texts, unknown_templates = [], set(), set()
    for relation, related_synsets in groups.items():
        for related_synset in related_synsets:
            for raw in get_definitions(related_synset):
                parsed = parse_definition(raw)
                unknown_templates.update(parsed["unknown_templates"])
                tokens = prepare_text(parsed["definition"])
                key = tuple(tokens)
                if not tokens or key in seen_texts:
                    continue
                seen_texts.add(key)
                glosses.append({
                    "relation": relation, "text": parsed["definition"],
                    "tokens": tokens, "source_id": get_synset_id(related_synset),
                })
    return glosses, sorted(unknown_templates)


def overlap_score(first, second):
    """Суммирует квадраты длин непересекающихся непрерывных совпадений."""
    used_first = [False] * len(first)
    used_second = [False] * len(second)
    total_score, matches = 0, []
    while True:
        best_length = best_i = best_j = 0
        for i in range(len(first)):
            if used_first[i] or first[i] == BOUNDARY:
                continue
            for j in range(len(second)):
                length = 0
                while (
                    i + length < len(first)
                    and j + length < len(second)
                    and not used_first[i + length]
                    and not used_second[j + length]
                    and first[i + length] != BOUNDARY
                    and first[i + length] == second[j + length]
                ):
                    length += 1
                if length > best_length:
                    best_length, best_i, best_j = length, i, j
        if best_length == 0:
            break
        points = best_length ** 2
        total_score += points
        matches.append((" ".join(first[best_i:best_i + best_length]), points))
        for offset in range(best_length):
            used_first[best_i + offset] = True
            used_second[best_j + offset] = True
    return total_score, matches


def rank_senses(synsets, text, start, end, extended=True):
    """Ранжирует кандидатов по совпадениям описаний со значениями слов контекста."""
    context = get_context_synsets(text, start, end)
    cache = {}

    def get_glosses(synset):
        sid = get_synset_id(synset)
        if sid not in cache:
            cache[sid] = get_extended_glosses(synset, extended=extended)
        return cache[sid]

    results = []
    for target_synset in synsets:
        total_score = 0
        contributions = Counter()
        details = []
        target_glosses, unknown = get_glosses(target_synset)
        for context_item in context:
            seen_pairs = set()
            for context_synset in context_item["synsets"]:
                context_glosses, _ = get_glosses(context_synset)
                for first in target_glosses:
                    for second in context_glosses:
                        pair_key = (tuple(first["tokens"]), tuple(second["tokens"]))
                        if pair_key in seen_pairs:
                            continue
                        seen_pairs.add(pair_key)
                        _, matches = overlap_score(first["tokens"], second["tokens"])
                        useful_matches = []
                        pair_score = 0
                        for fragment, points in matches:
                            if all(token in STOP_WORDS for token in fragment.split()):
                                continue
                            total_score += points
                            contributions[fragment] += points
                            pair_score += points
                            useful_matches.append((fragment, points))
                        if pair_score > 0:
                            details.append({
                                "context_word": context_item["word"],
                                "context_synset_id": get_synset_id(context_synset),
                                "target_relation": first["relation"],
                                "target_source_id": first["source_id"],
                                "target_text": first["text"],
                                "context_relation": second["relation"],
                                "context_source_id": second["source_id"],
                                "context_text": second["text"],
                                "score": pair_score, "matches": useful_matches,
                            })
        details.sort(key=lambda item: item["score"], reverse=True)
        results.append({
            "synset": target_synset, "score": total_score,
            "contributions": contributions, "details": details[:3],
            "gloss_count": len(target_glosses), "unknown_templates": unknown,
        })
    results.sort(key=lambda result: (-result["score"], get_synset_id(result["synset"])))
    return results, context


def choose_sense(ranking):
    """Возвращает статус выбора и лидеров; ничья не разрешается порядком ID."""
    if not ranking:
        return "no_candidates", []
    best_score = max(result["score"] for result in ranking)
    if best_score <= 0:
        return "zero", []
    winners = [result for result in ranking if result["score"] == best_score]
    return ("selected" if len(winners) == 1 else "tie"), winners
