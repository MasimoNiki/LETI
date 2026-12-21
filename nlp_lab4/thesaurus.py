from wiki_ru_wordnet import WikiWordnet


wn = WikiWordnet()


def get_synset_id(synset):
    """Возвращает ID синсета wiki-ru-wordnet 1.0.3."""
    return int(synset._id)


def get_synsets(word):
    """Возвращает синсеты леммы в устойчивом порядке по ID."""
    return sorted(wn.get_synsets(word), key=get_synset_id)


def get_words(synset):
    """Возвращает уникальные названия элементов синсета по алфавиту."""
    return sorted({word.lemma() for word in synset.get_words()})


def get_definitions(synset):
    """Возвращает непустые исходные определения без повторов."""
    definitions = []
    for word in sorted(synset.get_words(), key=lambda item: (item.lemma(), item.definition() or "")):
        definition = word.definition()
        if definition and definition not in definitions:
            definitions.append(definition)
    return definitions


def get_hypernyms(synset):
    """Возвращает непосредственные гиперонимы — более общие понятия."""
    return sorted(wn.get_hypernyms(synset), key=get_synset_id)


def get_hyponyms(synset):
    """Возвращает непосредственные гипонимы — более частные понятия."""
    return sorted(wn.get_hyponyms(synset), key=get_synset_id)
