"""Word-level language tags for Singlish: si-latin, en, si-script, num, emoji, other.

Small character n-gram naive Bayes seeded from word lists. Standard library only.
"""
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .script import has_emoji, has_sinhala

LABELS = ("si-latin", "en", "si-script", "num", "emoji", "other")


LATIN_LABELS = ("en", "si-latin")


# --- the English wordlist --------------------------------------------------

ENGLISH_WORDS = set("""
a about above across after again against all almost alone along already also
although always am among an and another any anybody anyone anything are
around as at away back bad be became because become been before began begin
behind being below beside best better between big both bring but buy by
call came can cannot care carry case catch caught change city close cold
come comes coming company could country course cut day dear did do does
doing done door down draw drink drive drop dry during each early easy eat
eight either else end enough even ever every everyone everything few fifty
first five for found four free friend from full give good got great green
had half hand happen hard has have he hello help her here high him his home
hope hour house how however i if important in inside instead into is it its
job just keep kind know last late later laugh leave left let life light
like line little live long look lot love low made make man many may maybe me
mean meet message middle might mind minute miss money month more morning
most mother move much must my name near need never new next nice night no
not now number of off often oh ok okay old on once one only open or other
our out over own page people phone place plan play please point put question
rain read ready really right room said same saw say school see seem send
sent set seven shall she should show side since sir sit six small so some
someone something soon sorry sound still stop street strong study such sun
sure take talk ten than thank thanks that the their them then there these
they thing think this three through time to today together told tomorrow
tonight too took top town try two under until up upon us use used very want
was watch water way we wear week well went were what when where whether
which while who whole whose why will with within without word work world
would write year yes yet you young your
party bye busy wait meet send hear fine great deal lot ok okay cool nice
today tonight tomorrow yesterday weekend
""".split())


# Words that are in the English wordlist but mean Sinhala in chat text.
# "me" is "මම" (I), "one" is "එක", "no" is "නෑ", "ne" is "නේ", "man" is
# "මන්", "eka" is "එක", "mama" is "මමත්". Section B §5b calls these out by
# name: they must be Sinhala by default, or every short message in the
# chat text gets mislabelled as English.
SINHALA_FREQUENT = set("""
me man one no ne eka mama
""".split())


# The effective English list: the wordlist minus the Sinhala-frequent words.
ENGLISH_CORE = ENGLISH_WORDS - SINHALA_FREQUENT


# Strong English function words. A token that is one of these is English
# unless the Sinhala-frequent list says otherwise.
ENGLISH_FUNCTION = set("""
the is you to and in it that for on with are this have be at not but they
he she will can would should could do does what when where who why how if
my your our their us them we i a an of so up more very just also then than
there here was were been being has had
""".split()) - SINHALA_FREQUENT


# --- number words ----------------------------------------------------------

NUMBER_WORDS = set("""
zero one two three four five six seven eight nine ten eleven twelve
thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty
thirty forty fifty sixty seventy eighty ninety hundred thousand million
""".split()) - SINHALA_FREQUENT


# --- the romanized-Sinhala seed vocabulary ---------------------------------

# The seed words for the "si-latin" class. They are the Singlish function
# words and the romanizations of the commonest Sinhala nouns, plus the
# common spelling variants.
SINGLISH_SEED_WORDS = set("""
mata me api ape oya oyata da ne eka mama nangi machan kohedha kohoma hari
ahanna thorana yamu enne yanne wenna inne giya thama mehe balanawa kawa
kiyala honda nadee kelle wadi wagah ithin para pani bath gaman mokada
ehenam aiyo widihala kala ekka kola nomada puluwan hodama lamai mey thawa
yana yanawa enna gala numba keli wenasa therunu gedara adara no one man
kohomada kohamada kawada kewada apii mataa gomaya
yamuwa thoranaa machang mchn kawda kwd mkd oyaata oyta bun bung harii
hariii nangee mokadha ehenm ahanna kelesa wela gana potha kanda peni
vale tikili kiri nowana thiyena balanna aapi appy
""".split())


# The romanized-Sinhala wordlist. A token in it is Singlish, even when the
# English wordlist also knows it ("para", "no", "one"): the Sinhala reading
# wins unless the surrounding context says English.
SINGLISH_CORE = SINGLISH_SEED_WORDS | SINHALA_FREQUENT


# --- token shapes ----------------------------------------------------------
_VOWELS = set("aeiou")


_WORD_RE = re.compile(r"^[A-Za-z]+(?:'[A-Za-z]+)?$")


_NUMBER_RE = re.compile(r"^[0-9]+(?:[.,][0-9]+)*$")


_HAS_DIGIT = re.compile(r"[0-9]")


_URLISH = re.compile(r"^(?:https?://|www\.)\S+$", re.IGNORECASE)


_HANDLE = re.compile(r"^@\w+$")


_HAS_UNDERSCORE = re.compile(r"_")


_MIXED_ALNUM = re.compile(r"^(?=.*[A-Za-z])(?=.*[0-9])")


NGRAM_N = 3


def char_ngrams(text: str, n: int = NGRAM_N) -> List[str]:
    """The character n-grams of a text, padded at the edges."""
    padded = "^" + text + "$"
    return [padded[i:i + n] for i in range(len(padded) - n + 1)]


class LangID:
    """The word-level tagger.

    A naive Bayes model over character n-grams decides the two Latin
    languages. The seed wordlists provide the training data; a labelled
    file can re-seed the model with your own vocabulary
    (``fit``). No third-party model is involved.
    """

    # How close the model's score must be to the decision boundary before
    # the bigram context is allowed to overrule it.
    CONTEXT_MARGIN = 6.0

    def __init__(self) -> None:
        self.ngrams: Dict[str, Dict[str, int]] = {}
        self.totals: Dict[str, int] = {}
        self.prior: Dict[str, float] = {}
        self.transitions: Dict[str, Dict[str, int]] = {}
        self.vocab = 1
        self._probs_en: Dict[str, float] = {}
        self._probs_si: Dict[str, float] = {}
        self._fit_seed()

    # -- seeding ----------------------------------------------------------

    def _fit_seed(self) -> None:
        seeds = {
            "en": [w for w in ENGLISH_CORE if w.isalpha()],
            "si-latin": sorted(SINGLISH_SEED_WORDS),
        }
        self._train(seeds)

    def _train(self, seeds: Dict[str, List[str]]) -> None:
        counts: Dict[str, Dict[str, int]] = {label: {} for label in seeds}
        totals: Dict[str, int] = {}
        for label, words in seeds.items():
            total = 0
            for word in words:
                for gram in char_ngrams(word.lower()):
                    counts[label][gram] = counts[label].get(gram, 0) + 1
                    total += 1
            totals[label] = total
        self.ngrams = counts
        self.totals = totals
        self.vocab = max(1, len(set(counts["en"]) | set(counts["si-latin"])))
        n_en = max(1, len(seeds["en"]))
        n_si = max(1, len(seeds["si-latin"]))
        self.prior = {
            "en": math.log(n_en / float(n_en + n_si)),
            "si-latin": math.log(n_si / float(n_en + n_si)),
        }
        # The seed lists are each internally consistent, so the transition
        # table starts as "a label tends to be followed by itself".
        self.transitions = {
            label: {label: totals[label]} for label in seeds
        }
        self._probs_en = self._gram_probabilities("en")
        self._probs_si = self._gram_probabilities("si-latin")

    def fit(self, rows: Sequence[Tuple[str, str]]) -> "LangID":
        """Re-seed the model from labelled rows and learn the bigrams."""
        by_label: Dict[str, List[str]] = {}
        for token, label in rows:
            if label not in LATIN_LABELS:
                continue
            by_label.setdefault(label, []).append(token)
        if by_label:
            self._train(by_label)
        self._learn_transitions(rows)
        return self

    def _learn_transitions(self, rows: Sequence[Tuple[str, str]]) -> None:
        """Learn the label of each (previous label, current label) pair."""
        counts: Dict[str, Dict[str, int]] = {}
        prev: Optional[str] = None
        for _, label in rows:
            if prev is not None:
                counts.setdefault(prev, {})
                counts[prev][label] = counts[prev].get(label, 0) + 1
            prev = label
        self.transitions = counts

    # -- scoring ----------------------------------------------------------

    def _gram_probabilities(self, label: str) -> Dict[str, float]:
        """The smoothed, class-normalized n-gram probabilities of a label."""
        counts = self.ngrams.get(label) or {}
        total = self.totals.get(label, 0)
        if not total:
            return {}
        denom = total + self.vocab
        return {g: (c + 1.0) / denom for g, c in counts.items()}

    def _llr(self, token: str) -> float:
        """The log-likelihood ratio of English over romanized Sinhala.

        Positive means the token looks more like English. The gram
        probabilities are class-normalized, so the much larger English
        wordlist does not drown the Singlish signal.
        """
        if not self._probs_en:
            return 0.0
        grams = char_ngrams(token.lower())
        score = 0.0
        for gram in grams:
            pe = self._probs_en.get(gram, 1.0 / (self.totals["en"] + self.vocab))
            ps = self._probs_si.get(gram, 1.0 / (self.totals["si-latin"] + self.vocab))
            score += math.log(pe / ps)
        return score

    def _transition_bonus(self, label: str, prev: Optional[str],
                          nxt: Optional[str]) -> float:
        """How much the neighbouring labels favour one label over the other."""
        bonus = 0.0
        for neighbour in (prev, nxt):
            if neighbour is None:
                continue
            table = self.transitions.get(neighbour) or {}
            if not table:
                continue
            total = sum(table.values())
            if not total:
                continue
            p = table.get(label, 0) / float(total)
            bonus += math.log(max(p, 1e-6))
        return bonus

    # -- classification ---------------------------------------------------

    @staticmethod
    def _is_number(token: str) -> bool:
        if _NUMBER_RE.match(token):
            return True
        if token.lower() in NUMBER_WORDS:
            return True
        # "0771234567" — digits with punctuation in the middle.
        stripped = re.sub(r"[^\d]", "", token)
        return bool(stripped) and stripped == re.sub(r"[^\d]", "", token) \
            and bool(re.fullmatch(r"[\d\s.,()+\-]+", token))

    def _rule_label(self, token: str) -> Optional[str]:
        """The label the exact rules give, or None when they do not apply."""
        if has_emoji(token):
            return "emoji"
        if has_sinhala(token):
            return "si-script"
        if _URLISH.match(token) or _HANDLE.match(token):
            return "other"
        if _HAS_UNDERSCORE.search(token):
            return "other"
        if _MIXED_ALNUM.search(token):
            return "other"
        if self._is_number(token):
            return "num"
        if not _WORD_RE.match(token):
            return "other"
        return None

    def classify(self, token: str, prev: Optional[str] = None,
                 nxt: Optional[str] = None) -> str:
        """The label of one token."""
        if not token:
            return "other"
        rule = self._rule_label(token)
        if rule is not None:
            return rule

        low = token.lower()
        # The Sinhala-frequent list wins over everything: "me", "man",
        # "one", "ne", "eka" and "mama" are English words, but they are
        # Sinhala words here, and a Sinhala speaker writes them constantly.
        if low in SINHALA_FREQUENT:
            return "si-latin"
        # The English function words are the next safest signal.
        if low in ENGLISH_FUNCTION:
            return "en"

        llr = self._llr(token)
        in_singlish = low in SINGLISH_CORE
        in_english = low in ENGLISH_CORE

        if in_singlish and in_english:
            # A word that is English *and* romanized Sinhala ("para" the
            # English word, "para" පර "but"). Only the context can settle
            # it, and when there is no context the Sinhala reading wins.
            context = self._context_label(prev, nxt)
            if context in ("en", "si-latin"):
                return context
            return "si-latin"
        if in_singlish:
            return "si-latin"
        if in_english:
            return "en"

        # An unknown Latin token: the char n-gram model decides.
        if abs(llr) < 1e-9:
            return "si-latin"
        return "en" if llr > 0 else "si-latin"

    def _context_label(self, prev: Optional[str], nxt: Optional[str]
                       ) -> Optional[str]:
        """The label the neighbouring tokens favour, if they agree."""
        votes: Dict[str, float] = {}
        for neighbour in (prev, nxt):
            if neighbour is None:
                continue
            table = self.transitions.get(neighbour) or {}
            if not table:
                continue
            total = sum(table.values())
            for label in LATIN_LABELS:
                p = table.get(label, 0) / float(total)
                votes[label] = votes.get(label, 0.0) + p
        if not votes:
            return None
        best = max(votes, key=lambda k: votes[k])
        total_votes = sum(votes.values())
        if total_votes and votes[best] / total_votes < 0.6:
            return None
        return best

    def tag_sequence(self, tokens: Sequence[str]) -> List[str]:
        """The labels of a token sequence, using the bigram context."""
        rough = [self._rule_label(t) or self._rough(t) for t in tokens]
        labels: List[str] = []
        for i, token in enumerate(tokens):
            prev = labels[i - 1] if i > 0 else None
            nxt = None
            if i + 1 < len(tokens):
                nxt = rough[i + 1]
            labels.append(self.classify(token, prev, nxt))
        return labels

    def _rough(self, token: str) -> Optional[str]:
        """A cheap guess at a token's label, for use as context."""
        if not token:
            return None
        rule = self._rule_label(token)
        if rule is not None:
            return rule
        low = token.lower()
        if low in SINHALA_FREQUENT:
            return "si-latin"
        if low in ENGLISH_CORE:
            return "en"
        return None


# --- accuracy measurement --------------------------------------------------

def read_labels(path: str) -> List[Tuple[str, str]]:
    """Read a ``token<TAB>label`` file."""
    rows: List[Tuple[str, str]] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(
                    "{}:{}: expected 'token<TAB>label'".format(path, lineno))
            rows.append((parts[0], parts[1]))
    return rows


def evaluate(tagger: LangID, rows: Sequence[Tuple[str, str]]
             ) -> Tuple[float, List[Tuple[str, str, str]]]:
    """The accuracy on labelled rows, plus every token that failed."""
    labels = tagger.tag_sequence([tok for tok, _ in rows])
    wrong: List[Tuple[str, str, str]] = []
    correct = 0
    for (token, want), got in zip(rows, labels):
        if got == want:
            correct += 1
        else:
            wrong.append((token, want, got))
    total = len(rows)
    return (correct / total if total else 0.0), wrong
