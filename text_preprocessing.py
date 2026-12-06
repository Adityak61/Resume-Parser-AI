# text_preprocessing.py
# This file handles cleaning and preprocessing of raw text.
# We use NLTK (Natural Language Toolkit) for this.
#
# What is text preprocessing?
# Raw text from a resume has a lot of noise — punctuation, capital
# letters, common words like "the", "is", "a" that carry no meaning.
# We clean all that up so our ML model gets better input.

import re
import ssl
import string
import nltk

# ─────────────────────────────────────────────────────────────
# NLTK DATA DOWNLOAD
# NLTK needs some data files to work:
#   - punkt / punkt_tab : for splitting text into sentences/words (tokenization)
#   - stopwords : common words to remove ("the", "is", "in", etc.)
#   - wordnet   : for lemmatization (reducing words to their base form)
#
# macOS SSL fix: macOS ships with its own SSL certificates that Python
# doesn't use by default, causing NLTK downloads to fail with a certificate
# error. We tell Python to skip SSL verification just for these downloads.
# ─────────────────────────────────────────────────────────────
def _fix_ssl():
    """Apply macOS SSL certificate fix so NLTK can download its data."""
    try:
        _create_unverified = ssl._create_unverified_context
    except AttributeError:
        pass  # Not needed on this platform
    else:
        ssl._create_default_https_context = _create_unverified


def download_nltk_data():
    """Download required NLTK data if not already present."""
    _fix_ssl()  # Apply SSL fix before any download attempt

    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except (LookupError, OSError):
            # LookupError  → resource not found at all
            # OSError      → resource directory exists but is incomplete/corrupt
            nltk.download(name, quiet=True)


# Run the download check when this file is imported
download_nltk_data()

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Create a lemmatizer object once (reuse it for efficiency)
lemmatizer = WordNetLemmatizer()

# Get the English stopwords list from NLTK
# Example stopwords: "the", "is", "in", "and", "a", "to" ...
STOP_WORDS = set(stopwords.words("english"))


def preprocess_text(text):
    """
    Clean and preprocess raw text for NLP analysis.

    Pipeline:
        1. Lowercase  → "Python Developer" becomes "python developer"
        2. Remove URLs → remove http://... links
        3. Remove punctuation → remove . , ! @ # etc.
        4. Tokenize   → split "python developer" into ["python", "developer"]
        5. Remove stopwords → remove "the", "is", "in", etc.
        6. Lemmatize  → "running" → "run", "developers" → "developer"
        7. Rejoin into a clean string

    Args:
        text (str): Raw text from a resume or job description.

    Returns:
        str: A cleaned, preprocessed version of the text.
    """
    if not text or not isinstance(text, str):
        return ""

    # Step 1: Lowercase everything
    text = text.lower()

    # Step 2: Remove URLs (http://... or www....)
    text = re.sub(r'http\S+|www\S+', '', text)

    # Step 3: Remove email addresses (we extract them separately)
    text = re.sub(r'\S+@\S+', '', text)

    # Step 4: Remove punctuation
    # string.punctuation contains: !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Step 5: Remove extra whitespace and numbers
    text = re.sub(r'\d+', '', text)       # remove numbers
    text = re.sub(r'\s+', ' ', text)      # collapse multiple spaces
    text = text.strip()

    # Step 6: Tokenize — split the text into a list of individual words
    tokens = word_tokenize(text)

    # Step 7: Remove stopwords — words like "the", "and", "is" add no meaning
    tokens = [word for word in tokens if word not in STOP_WORDS]

    # Step 8: Lemmatize — reduce words to their base/root form
    # Example: "experiences" → "experience", "developing" → "develop"
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    # Step 9: Filter out very short tokens (single characters are noise)
    tokens = [word for word in tokens if len(word) > 1]

    # Rejoin all tokens back into a single string
    cleaned_text = ' '.join(tokens)

    return cleaned_text


def get_tokens(text):
    """
    Return preprocessed text as a list of tokens (words).
    Useful when you need individual words instead of a full string.

    Args:
        text (str): Raw text.

    Returns:
        list: List of cleaned word tokens.
    """
    cleaned = preprocess_text(text)
    if not cleaned:
        return []
    return cleaned.split()
