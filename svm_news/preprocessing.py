"""Section 3 de l'article : tokenisation, stemming, stop words, MinDF, TF-IDF."""
import re
from functools import lru_cache

import nltk
import numpy as np
import scipy.sparse as sp
from nltk.corpus import stopwords as _nltk_stopwords
from nltk.stem import PorterStemmer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

_TOKEN = re.compile(r"[a-z]{2,}")
_stemmer = PorterStemmer()

# L'article (┬º3.2.1) cite NLTK et parle d'┬½ environ 2000 stop words ┬╗, chiffre que
# aucune liste standard n'atteint : on utilise l'union des listes NLTK (cit├®e par
# l'article) et scikit-learn, soit ~360 mots.
try:
    _nltk_stopwords.words("english")
except LookupError:
    nltk.download("stopwords", quiet=True)
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) | frozenset(_nltk_stopwords.words("english"))


@lru_cache(maxsize=None)
def _stem(word):
    return _stemmer.stem(word)


def tokenize(text):
    """3.2.1 Tokenisation : le texte devient une liste de mots en minuscules."""
    return _TOKEN.findall(text.lower())


def preprocess_steps(text, stop_words=STOP_WORDS):
    """Retourne les trois ├®tapes pour les afficher : tokens, racines, racines sans stop words.
    Les stop words sont reconnus sur le mot d'origine, puis on garde sa racine."""
    tokens = tokenize(text)
    stems = [_stem(t) for t in tokens]
    kept = [s for s, t in zip(stems, tokens) if t not in stop_words]
    return {"tokens": tokens, "stems": stems, "sans_stop": kept}


def preprocess(text, stop_words=ENGLISH_STOP_WORDS):
    return " ".join(preprocess_steps(text, stop_words)["sans_stop"])


def preprocess_corpus(texts):
    return [preprocess(t) for t in texts]


class ArticleTfidf(BaseEstimator, TransformerMixin):
    """├ëquations (24) et (25) de l'article.
    TF(t, d) = occurrences de t / nombre de termes retenus du document
    IDF(t)   = log(|D| / DF(t))      (logarithme n├®p├®rien)
    poids    = TF x IDF
    min_df : on garde les mots pr├®sents dans au moins min_df documents (MinDF, section 3.2.2)."""

    def __init__(self, min_df=2, max_features=2000):
        self.min_df = min_df
        self.max_features = max_features

    def fit(self, docs, y=None):
        self.cv_ = CountVectorizer(analyzer=str.split, min_df=self.min_df, max_features=self.max_features)
        counts = self.cv_.fit_transform(docs)
        self.df_ = np.asarray((counts > 0).sum(axis=0)).ravel()
        self.idf_ = np.log(counts.shape[0] / self.df_)
        return self

    def transform(self, docs):
        counts = self.cv_.transform(docs).astype(float)
        length = np.maximum(np.asarray(counts.sum(axis=1)).ravel(), 1.0)
        X = (sp.diags(1.0 / length) @ counts @ sp.diags(self.idf_)).tocsr()
        return X

    @property
    def vocabulary(self):
        return self.cv_.get_feature_names_out()
