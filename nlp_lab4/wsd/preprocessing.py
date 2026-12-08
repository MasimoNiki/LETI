"""Общая морфология; ограниченная коррекция неизвестных слов с явным следом."""
from dataclasses import dataclass
from functools import lru_cache
import pymorphy3
from .target import MarkedText, tokenize
from .thesaurus import canonical

POS_MAP = {'NOUN':'N','VERB':'V','INFN':'V','ADJF':'A','ADJS':'A',
           'PRTF':'A','PRTS':'A','COMP':'A'}
FUNCTION_POS = {'PREP','CONJ','PRCL','NPRO','INTJ'}
# Общие связки и служебная лексика определений; не подсказки для конкретных слов.
BOILERPLATE = set('быть это являться представлять собой обычно например также '
                  'такой некоторый который какой-либо что-либо один весь очень'.split())
LETTERS = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя'

@dataclass(frozen=True)
class WordAnalysis:
    lemma: str
    pos: str | None
    wn_pos: str | None
    content: bool
    known: bool = True
    correction: str | None = None

@dataclass(frozen=True)
class InputToken:
    index: int
    surface: str
    analysis: WordAnalysis
    is_target: bool
    use_in_context: bool
    reason: str

@dataclass(frozen=True)
class PreparedText:
    marked: MarkedText
    tokens: tuple[InputToken, ...]
    target: InputToken
    context: tuple[InputToken, ...]

@dataclass(frozen=True)
class GlossToken:
    lemma: str
    content: bool

class Preprocessor:
    def __init__(self, thesaurus=None, correct_spelling=True):
        self.morph = pymorphy3.MorphAnalyzer()
        self.thesaurus = thesaurus
        self.correct_spelling = correct_spelling

    def _from_parse(self, parsed, correction=None):
        lemma = canonical(parsed.normal_form)
        pos = parsed.tag.POS
        return WordAnalysis(lemma, pos, POS_MAP.get(pos),
                            pos not in FUNCTION_POS and 'Apro' not in parsed.tag
                            and lemma not in BOILERPLATE,
                            parsed.is_known, correction)

    @lru_cache(maxsize=100000)
    def analyze(self, word):
        return self._from_parse(self.morph.parse(word.lower())[0])

    @lru_cache(maxsize=5000)
    def _correct(self, word):
        if not (3 <= len(word) <= 24) or any(c not in LETTERS for c in word):
            return None
        variants = {}
        for i in range(len(word)):
            variants[word[:i]+word[i+1:]] = 1.0
            if i+1 < len(word):
                variants[word[:i]+word[i+1]+word[i]+word[i+2:]] = 0.9
            for letter in LETTERS:
                if letter != word[i]:
                    # Общая русская орфографическая путаница о/ё после шипящих.
                    cost = 0.3 if i and word[i-1] in 'жшчщ' and {letter,word[i]} == {'о','ё'} else 1.0
                    form = word[:i]+letter+word[i+1:]
                    variants[form] = min(variants.get(form, 10), cost)
        for i in range(len(word)+1):
            for letter in LETTERS:
                variants.setdefault(word[:i]+letter+word[i:], 1.0)
        proposals = {}
        for form, cost in variants.items():
            if form == word or not self.morph.word_is_known(form):
                continue
            for parsed in self.morph.parse(form):
                a = self._from_parse(parsed, form)
                if (a.wn_pos and a.content and a.known and self.thesaurus
                        and self.thesaurus.find_senses(a.lemma, a.wn_pos)):
                    rank = (cost, -parsed.score, form)
                    key = (a.lemma, a.wn_pos)
                    if key not in proposals or rank < proposals[key][0]:
                        proposals[key] = (rank, a)
        ordered = sorted(proposals.values(), key=lambda item:item[0])
        if ordered and (len(ordered) == 1 or ordered[1][0][0]-ordered[0][0][0] >= 0.3):
            return ordered[0][1]
        return None  # Не угадываем между равноправными исправлениями.

    def prepare(self, marked, window=5, has_senses=None):
        if window < 0:
            raise ValueError('Размер окна должен быть >= 0.')
        raw = tokenize(marked.text)
        target_index = next(i for i,t in enumerate(raw)
                            if (t.start,t.end)==(marked.target_start,marked.target_end))
        result=[]
        for i, token in enumerate(raw):
            a = self.analyze(token.text)
            in_window = not window or abs(i-target_index) <= window
            reason = 'целевое вхождение' if i==target_index else 'контекст'
            if i != target_index and not in_window:
                result.append(InputToken(i,token.text,a,False,False,'вне окна'))
                continue
            if has_senses and a.wn_pos and not has_senses(a.lemma,a.wn_pos):
                for parsed in self.morph.parse(token.text.lower())[1:]:
                    alternative=self._from_parse(parsed)
                    if alternative.wn_pos == a.wn_pos and has_senses(alternative.lemma,alternative.wn_pos):
                        a=alternative
                        reason += '; альтернативный морфологический разбор'
                        break
            if not a.known and self.correct_spelling:
                corrected=self._correct(token.text.lower())
                if corrected:
                    a=corrected
                    reason += f'; исправление {token.text} -> {a.correction}'
            use = i!=target_index and a.content and a.wn_pos is not None
            if i!=target_index and not use:
                reason='служебное слово или неподдерживаемая часть речи'
            result.append(InputToken(i,token.text,a,i==target_index,use,reason))
        tokens=tuple(result)
        return PreparedText(marked,tokens,tokens[target_index],tuple(t for t in tokens if t.use_in_context))

    @lru_cache(maxsize=50000)
    def gloss_tokens(self,text):
        result=[]; end=0
        for token in tokenize(text):
            if text[end:token.start].strip(): result.append(None)
            a=self.analyze(token.text)
            result.append(GlossToken(a.lemma,a.content))
            end=token.end
        return tuple(result)
