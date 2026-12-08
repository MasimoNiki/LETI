"""Постоянный JSON/GZIP-кэш собственных описаний и глобальных частот."""
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
from importlib.metadata import version
import json
from math import log
from pathlib import Path
import os
from .preprocessing import GlossToken

CACHE_VERSION = 3

@dataclass(frozen=True)
class Field:
    sid: str
    source: str
    relation: str
    text: str
    tokens: tuple
    weight: float

class Resources:
    def __init__(self, thesaurus, preprocessor, cache_dir=None, progress=None, neighbor_power=0.5):
        if neighbor_power < 0:
            raise ValueError('Степень нормализации числа соседей должна быть >= 0.')
        self.thesaurus, self.preprocessor = thesaurus, preprocessor
        self.neighbor_power = neighbor_power
        self.settings = {'cache_schema': CACHE_VERSION, 'title': 1.0, 'definition': 1.0,
                         'synonym': 0.85, 'hyper': 0.30, 'hypo': 0.20,
                         'neighbor_power': neighbor_power, 'noun_title_verb_filter': True,
                         'idf_exponent': 2, 'distance_coefficient': 0.25,
                         'field_length_scale': 12, 'max_semantic_matches_per_context_word': 3}
        root = Path(cache_dir) if cache_dir else thesaurus.path.parent / '.wsd_cache'
        stat = thesaurus.path.stat()
        identity = {'schema':CACHE_VERSION,'size':stat.st_size,'mtime':stat.st_mtime_ns,
                    'morph':version('pymorphy3'),'dict':version('pymorphy3-dicts-ru')}
        key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
        self.cache_path=root/f'profiles_{key}.json.gz'
        loaded=None
        if self.cache_path.is_file():
            try:
                with gzip.open(self.cache_path,'rt',encoding='utf-8') as f: loaded=json.load(f)
                if loaded['identity']!=identity: loaded=None
            except (OSError,ValueError,KeyError): loaded=None
        if loaded is None:
            if progress: progress('Первая подготовка описаний RuWordNet; результат будет сохранён в кэше.')
            own={}; df=Counter()
            for i,sense in enumerate(thesaurus.synsets.values(),1):
                fields=[]; seen=set(); terms=set()
                for source,text,weight in [('title',sense.title,1.0),
                    ('definition',sense.definition,1.0),
                    *[('synonym',word,0.85) for word in sense.lemmas]]:
                    if not text.strip(): continue
                    tokens=preprocessor.gloss_tokens(text)
                    # RuWordNet иногда называет именное понятие глагольной
                    # фразой. Инфинитив из такой метки не является синонимом
                    # существительного и создаёт ложные пересечения описаний.
                    if source == 'title' and sense.pos == 'N':
                        tokens=tuple(None if t and preprocessor.analyze(t.lemma).wn_pos == 'V'
                                     else t for t in tokens)
                    encoded=tuple((t.lemma,t.content) if t else None for t in tokens)
                    if encoded in seen: continue
                    seen.add(encoded)
                    fields.append([source,text,weight,encoded])
                    terms.update(t.lemma for t in tokens if t and t.content)
                own[sense.id]=fields
                df.update(terms)
                if progress and i % 10000 == 0: progress(f'Подготовлено {i}/{len(thesaurus.synsets)} синсетов.')
            loaded={'identity':identity,'n':len(own),'df':dict(df),'own':own}
            root.mkdir(parents=True,exist_ok=True)
            temporary=self.cache_path.with_name(self.cache_path.name+f'.{os.getpid()}.part')
            try:
                with gzip.open(temporary,'wt',encoding='utf-8') as f:
                    json.dump(loaded,f,ensure_ascii=False,separators=(',',':'))
                temporary.replace(self.cache_path)
            finally: temporary.unlink(missing_ok=True)
        n=loaded['n']; denominator=log(n+1)
        self.idf={word:(log((n+1)/(count+1))/denominator)**2
                  for word,count in loaded['df'].items()}
        self.own={}
        for sid,fields in loaded['own'].items():
            self.own[sid]=tuple(Field(sid,source,'own',text,
                tuple(GlossToken(*t) if t else None for t in tokens),weight)
                for source,text,weight,tokens in fields)

    def expanded(self,sid):
        result=list(self.own[sid])
        for relation,relatives,weight in [
            ('hyper',self.thesaurus.get_hypernyms(sid),0.30),
            ('hypo',self.thesaurus.get_hyponyms(sid),0.20)]:
            weight /= max(1,len(relatives)) ** self.neighbor_power
            for sense in relatives:
                for field in self.own[sense.id]:
                    result.append(Field(field.sid,field.source,relation,field.text,
                                        field.tokens,field.weight*weight))
        return tuple(result)
