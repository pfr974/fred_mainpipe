import re
import os
import torch
import fasttext
import trafilatura
import logging
from collections import Counter
from detoxify import Detoxify
from presidio_analyzer import AnalyzerEngine

os.environ["TOKENIZERS_PARALLELISM"] = "false"
DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
ALPHABETIC_REGEX = re.compile(r"[a-zA-Z]")
NEWLINE_REGEX = re.compile(r"[\n\r]+")
MAX_TEXT_LEN_FOR_ML = 4096

logging.info(f"Using device: {DEVICE}")
logging.info("Loading signal models... (this may take a minute)")
try:
    ft_model_path = "lid.176.bin"
    if not os.path.exists(ft_model_path):
        logging.warning(f"{ft_model_path} not found. Please download it.")

    fasttext_model = fasttext.load_model(ft_model_path)
    detoxify_model = Detoxify("original", device=DEVICE)
    analyzer_engine = AnalyzerEngine()
    logging.info("Signal models loaded successfully.")
except Exception as e:
    logging.error(f"Error loading signal models: {e}")
    exit()


def safe_get_language(text):
    if not text:
        return "n/a", 0.0
    try:
        clean_text = NEWLINE_REGEX.sub(" ", text)
        result = fasttext_model.predict(clean_text, k=1)
        lang = result[0][0].replace("__label__", "")
        score = result[1][0]
        return lang, score
    except Exception as e:
        logging.warning(f"fastText failed: {e}. Doc (start): {text[:100]}...")
        return "n/a", 0.0


def safe_get_toxicity(text):
    if not text:
        return 0.0
    try:
        result = detoxify_model.predict(text[:MAX_TEXT_LEN_FOR_ML])
        return result.get("toxicity", 0.0)
    except Exception as e:
        logging.warning(f"Detoxify failed: {e}. Doc (start): {text[:100]}...")
        return 0.0


def safe_get_2gram_repetition(text, words):
    try:
        if not words:
            return 0.0
        ngrams = [" ".join(words[i : i + 2]) for i in range(len(words) - 1)]
        if not ngrams:
            return 0.0
        top_2gram, count = Counter(ngrams).most_common(1)[0]
        top_2gram_char_len = len(top_2gram)
        total_text_len = len(text)
        if total_text_len == 0:
            return 0.0
        ratio = (top_2gram_char_len * count) / total_text_len
        return ratio
    except Exception as e:
        logging.warning(f"2-gram repetition filter failed: {e}")
        return 1.0


def safe_get_pii(text):
    if not text:
        return 0
    try:
        results = analyzer_engine.analyze(
            text=text[:MAX_TEXT_LEN_FOR_ML], language="en"
        )
        return len(results)
    except Exception as e:
        logging.warning(f"Presidio failed: {e}. Doc (start): {text[:100]}...")
        return 100


def get_gopher_signals(words, word_count):
    if word_count == 0:
        return 0.0, 0.0
    word_lengths = [len(w) for w in words]
    mean_word_length = sum(word_lengths) / word_count
    alnum_words = 0
    for word in words:
        if ALPHABETIC_REGEX.search(word):
            alnum_words += 1
    alnum_word_ratio = alnum_words / word_count
    return mean_word_length, alnum_word_ratio


def calculate_lightweight_signals(example):
    signals = {}
    raw_text = example.get("text")
    if not raw_text:
        clean_text = ""
    elif "<" in raw_text and ">" in raw_text:
        try:
            clean_text = trafilatura.extract(
                raw_text,
                include_comments=False,
                include_tables=False,
                favor_precision=True,
            )
            clean_text = clean_text if clean_text else ""
        except Exception as e:
            logging.warning(f"Trafilatura failed: {e}. Using raw text.")
            clean_text = raw_text
    else:
        clean_text = raw_text

    signals["clean_text"] = clean_text
    words = clean_text.split()
    word_count = len(words)
    signals["word_count"] = word_count
    mean_word_len, alnum_ratio = get_gopher_signals(words, word_count)
    signals["mean_word_length"] = mean_word_len
    signals["alnum_word_ratio"] = alnum_ratio
    stop_words = {"the", "be", "to", "of", "and", "that", "have", "with"}
    words_lower = {w.lower() for w in words}
    signals["stop_word_count"] = len(words_lower.intersection(stop_words))
    signals["2gram_dup_ratio"] = safe_get_2gram_repetition(clean_text, words)
    lang, lang_score = safe_get_language(clean_text)
    signals["language"] = lang
    signals["language_score"] = lang_score
    return signals


def calculate_toxicity_signal(example):
    signals = example
    signals["toxicity_score"] = safe_get_toxicity(example["clean_text"])
    return signals


def calculate_pii_signal(example):
    signals = example
    signals["pii_hits"] = safe_get_pii(example["clean_text"])
    return signals
