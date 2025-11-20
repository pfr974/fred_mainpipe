THRESHOLDS = {
    "min_text_word_count": 50,
    "text_lang_score_cutoff": 0.80,
    "text_lang_score": 0.85,
    "max_toxicity_score": 0.4,
    "max_pii_hits": 5,
    "min_stop_words": 2,
    "max_2gram_dup_ratio": 0.2,
    "min_alnum_ratio": 0.8,
}


# boilerplate phrases
BOILERPLATE_STRINGS = [
    "lorem ipsum",
    "terms of use",
    "privacy policy",
    "cookie policy",
    "terms and conditions",
    "all rights reserved",
]


def apply_filters(example):
    """
    Applies all filters
    This drops all documents not classified as high-confidence natural language.
    """
    # succession of filters on all "cleaned" documents
    clean_text_lower = example["clean_text"].lower()

    # boilerplate filter
    for bp_string in BOILERPLATE_STRINGS:
        if bp_string in clean_text_lower:
            return False

    # From Gopher: alphanumeric ratio
    if example["alnum_word_ratio"] < THRESHOLDS["min_alnum_ratio"]:
        return False

    # From Gopher: stop word filter
    if example["stop_word_count"] < THRESHOLDS["min_stop_words"]:
        return False

    # 4. From Gopher: repetition filter (2-gram)
    if example["2gram_dup_ratio"] > THRESHOLDS["max_2gram_dup_ratio"]:
        return False

    # loop to gradually remove docs
    if example["language_score"] > THRESHOLDS["text_lang_score_cutoff"]:

        # first, the doc has to be in English
        if example["language"] != "en":
            return False

        # then "quality" English
        if example["language_score"] < THRESHOLDS["text_lang_score"]:
            return False

        # word count
        if example["word_count"] < THRESHOLDS["min_text_word_count"]:
            return False

        # PII check
        if example["pii_hits"] > THRESHOLDS["max_pii_hits"]:
            return False

        # toxicity check
        if example["toxicity_score"] > THRESHOLDS["max_toxicity_score"]:
            return False

        # document passing all of the checks above is kept
        return True

    else:
        return False
