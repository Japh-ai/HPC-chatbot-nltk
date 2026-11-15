"""Text preprocessing for the HPC assistant: tokenize, normalize, remove stopwords, lemmatize/stem."""

import re

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4", "averaged_perceptron_tagger_eng"]:
    nltk.download(resource, quiet=True)

# Negations change the meaning ("don't cancel my job"), so they are kept
NEGATIONS = {"no", "not", "nor"}
STOP_WORDS = set(stopwords.words("english")) - NEGATIONS

lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()


def tokenize(text):
    """Split text into word tokens."""
    return word_tokenize(text)


def normalize(tokens):
    """Lowercase, expand "n't" to "not", and keep only letters.

    Tokens with symbols are split into their words ("oom-kill" -> "oom", "kill";
    "--mem" -> "mem"), and numbers and single letters are dropped.
    """
    normalized = []
    for token in tokens:
        token = token.lower()
        if token == "n't":
            token = "not"
        normalized.extend(word for word in re.findall(r"[a-z]+", token) if len(word) > 1)
    return normalized


def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOP_WORDS]


def _wordnet_pos(tag):
    """Map a Penn Treebank POS tag to the WordNet POS the lemmatizer expects."""
    return {"J": wordnet.ADJ, "V": wordnet.VERB, "R": wordnet.ADV}.get(tag[0], wordnet.NOUN)


def lemmatize(tokens):
    """Reduce each word to its dictionary form, using its part of speech ("running" -> "run")."""
    return [lemmatizer.lemmatize(t, _wordnet_pos(tag)) for t, tag in nltk.pos_tag(tokens)]


def stem(tokens):
    """Cut each word to its root with the Porter stemmer ("running" -> "run", "status" -> "statu")."""
    return [stemmer.stem(t) for t in tokens]


def preprocess(text, method="lemma"):
    """Full pipeline: tokenize -> normalize -> remove stopwords -> lemmatize (or stem)."""
    tokens = remove_stopwords(normalize(tokenize(text)))
    return lemmatize(tokens) if method == "lemma" else stem(tokens)


def preprocess_stem(text):
    return preprocess(text, method="stem")


def preprocess_text(text):
    """Preprocessed text as a single string (input for the character n-gram features)."""
    return " ".join(preprocess(text))
