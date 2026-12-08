"""RuWordNet: три пакетных чтения SQLite, затем поиск в памяти."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import sqlite3

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / 'data' / 'ruwordnet-2021.db'

def canonical(text):
    return text.strip().lower().replace('ё', 'е')

@dataclass(frozen=True)
class SynsetData:
    id: str
    title: str
    definition: str
    pos: str
    lemmas: tuple[str, ...]

class Thesaurus:
    def __init__(self, db_path=DEFAULT_DB_PATH):
        self.path = Path(db_path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f'База RuWordNet не найдена: {self.path}')
        with sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True) as db:
            raw = db.execute('SELECT id,title,definition,part_of_speech FROM synset').fetchall()
            entries = db.execute('SELECT lemma,synset_id,name FROM sense').fetchall()
            edges = db.execute('SELECT hyponym_id,hypernym_id FROM hypernym_relation').fetchall()
        names = defaultdict(set)
        index = defaultdict(set)
        for lemma, sid, name in entries:
            if name:
                names[sid].add(name.strip().lower())
            if lemma:
                index[canonical(lemma)].add(sid)
        self.synsets = {sid: SynsetData(sid, title or '', definition or '', pos,
                                       tuple(sorted(names[sid])))
                        for sid, title, definition, pos in raw}
        self.index = {word: tuple(sorted(ids)) for word, ids in index.items()}
        hyper, hypo = defaultdict(set), defaultdict(set)
        for child, parent in edges:
            if child in self.synsets and parent in self.synsets and child != parent:
                hyper[child].add(parent)
                hypo[parent].add(child)
        self.hyper = {k: tuple(sorted(v)) for k, v in hyper.items()}
        self.hypo = {k: tuple(sorted(v)) for k, v in hypo.items()}

    def find_senses(self, lemma, pos=None):
        if pos is not None and pos not in {'N','V','A'}:
            raise ValueError('Часть речи должна быть N, V или A.')
        return tuple(self.synsets[sid] for sid in self.index.get(canonical(lemma), ())
                     if pos is None or self.synsets[sid].pos == pos)

    def get_synset(self, synset_id):
        return self.synsets[synset_id]

    def get_synonyms(self, synset_id, exclude=None):
        return tuple(w for w in self.synsets[synset_id].lemmas
                     if exclude is None or canonical(w) != canonical(exclude))

    def get_hypernyms(self, synset_id):
        return tuple(self.synsets[s] for s in self.hyper.get(synset_id, ()))

    def get_hyponyms(self, synset_id):
        return tuple(self.synsets[s] for s in self.hypo.get(synset_id, ()))

    def close(self):
        pass  # SQLite-соединение закрыто сразу после пакетного чтения.
