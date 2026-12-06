
import re

from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler


def normalize_for_similarity(value):
    """Prepare a value for similarity comparison."""

    if value is None:
        return ""

    if not isinstance(value, str):
        return ""

    value = value.casefold().strip()
    value = re.sub(r"\s+", " ", value)

    return value


def exact_similarity(value1, value2):
    value1 = normalize_for_similarity(value1)
    value2 = normalize_for_similarity(value2)

    if not value1 or not value2:
        return None

    return float(value1 == value2)


def jaccard_similarity(value1, value2):
    value1 = normalize_for_similarity(value1)
    value2 = normalize_for_similarity(value2)

    if not value1 or not value2:
        return None

    tokens1 = set(re.findall(r"\w+", value1))
    tokens2 = set(re.findall(r"\w+", value2))

    if not tokens1 or not tokens2:
        return None

    intersection = tokens1 & tokens2
    union = tokens1 | tokens2

    return len(intersection) / len(union)


def levenshtein_similarity(value1, value2):
    value1 = normalize_for_similarity(value1)
    value2 = normalize_for_similarity(value2)

    if not value1 or not value2:
        return None

    return fuzz.ratio(value1, value2) / 100


def jaro_winkler_similarity(value1, value2):
    value1 = normalize_for_similarity(value1)
    value2 = normalize_for_similarity(value2)

    if not value1 or not value2:
        return None

    return JaroWinkler.normalized_similarity(value1, value2)
