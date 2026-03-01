"""
utils/preprocessor.py
---------------------
Text cleaning and normalisation pipeline for news articles.
Handles:
  • Lowercasing
  • URL / HTML removal
  • Punctuation stripping
  • Number normalisation
  • Stopword removal (lightweight built-in list)
  • Whitespace normalisation
"""

import re
import string

# Lightweight English stopword list (no NLTK dependency required)
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "up", "about", "into", "through",
    "during", "before", "after", "above", "below", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "having", "do",
    "does", "did", "doing", "will", "would", "shall", "should", "may",
    "might", "must", "can", "could", "not", "no", "nor", "so", "yet",
    "both", "either", "neither", "each", "few", "more", "most", "other",
    "some", "such", "than", "too", "very", "just", "that", "this", "these",
    "those", "i", "me", "my", "myself", "we", "our", "ours", "you", "your",
    "he", "him", "his", "she", "her", "it", "its", "they", "them", "their",
    "what", "which", "who", "whom", "when", "where", "why", "how", "all",
    "also", "as", "at", "s", "t", "don", "re", "ve", "m", "ll", "d",
}


def remove_urls(text: str) -> str:
    """Remove http/https URLs and www links."""
    return re.sub(r'https?://\S+|www\.\S+', ' ', text)


def remove_html_tags(text: str) -> str:
    """Strip HTML / XML tags."""
    return re.sub(r'<[^>]+>', ' ', text)


def remove_punctuation(text: str) -> str:
    """Replace punctuation with spaces."""
    translator = str.maketrans(string.punctuation, ' ' * len(string.punctuation))
    return text.translate(translator)


def normalise_numbers(text: str) -> str:
    """Replace standalone digit sequences with the token <NUM>."""
    return re.sub(r'\b\d+\b', '<NUM>', text)


def remove_extra_whitespace(text: str) -> str:
    """Collapse multiple spaces / newlines into a single space."""
    return re.sub(r'\s+', ' ', text).strip()


def remove_stopwords(text: str) -> str:
    """Remove common English stopwords."""
    return ' '.join(word for word in text.split() if word not in STOPWORDS)


def clean_text(text: str, remove_stops: bool = True, normalise_nums: bool = True) -> str:
    """
    Full preprocessing pipeline.

    Parameters
    ----------
    text : str
        Raw input text.
    remove_stops : bool
        Whether to remove stopwords (default True).
    normalise_nums : bool
        Whether to replace numbers with <NUM> token (default True).

    Returns
    -------
    str
        Cleaned, normalised text ready for TF-IDF vectorisation.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = remove_urls(text)
    text = remove_html_tags(text)
    text = remove_punctuation(text)

    if normalise_nums:
        text = normalise_numbers(text)

    text = remove_extra_whitespace(text)

    if remove_stops:
        text = remove_stopwords(text)

    return text


# ── Quick self-test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = (
        "BREAKING: Scientists at MIT discovered a CURE for cancer! "
        "Visit https://fake-news.com/story for details. "
        "<b>Big Pharma</b> is HIDING this from 7,000,000 people!!"
    )
    cleaned = clean_text(sample)
    print("Original:", sample)
    print("Cleaned: ", cleaned)
