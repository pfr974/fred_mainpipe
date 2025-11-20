import os
import logging
from datasets import load_dataset
from transformers import AutoTokenizer
from .signals import (
    calculate_lightweight_signals,
    calculate_toxicity_signal,
    calculate_pii_signal,
)
from .filters import apply_filters


# main execution
def main():
    OUTPUT_DIR = "output"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logging.info("Loading dataset sample...")
    try:
        full_dataset = load_dataset(
            "json", data_files={"train": "mainpipe_data_v1.jsonl"}
        )["train"]
        # Read doc count from environment variable, default to 10000
        doc_count = int(os.getenv("DOC_COUNT", 10000))
        logging.info(f"Processing {doc_count} documents for this run...")
        # we take a random set, fixed seed
        sample_dataset = full_dataset.shuffle(seed=42).select(range(doc_count))
        logging.info(f"Loaded sample of {len(sample_dataset)} documents.")
    except Exception as e:
        logging.error(f"Failed to load dataset: {e}")
        return

    # Stage 1: lightweight Signals ---
    logging.info("1] Calculating lightweight signals...")
    signal_dataset = sample_dataset.map(
        calculate_lightweight_signals, num_proc=os.cpu_count() #parallel
    )

    # Stage 2: Toxicity
    # single  thread via num_proc=None
    logging.info("2] Calculating toxicity... (slow)")
    signal_dataset = signal_dataset.map(calculate_toxicity_signal, num_proc=None)

    # Stage 3: PII
    # single  thread via num_proc=None
    logging.info("3] Calculating PII... (slow)")
    signal_dataset = signal_dataset.map(calculate_pii_signal, num_proc=None)

    logging.info("All signal calculation complete.")

    logging.info("Exporting full signal dataset for inspection/deep dive...")
    try:
        eda_path = os.path.join(OUTPUT_DIR, "all_docs_with_signals.jsonl")
        signal_dataset.to_json(eda_path, lines=True)
        logging.info(f"Successfully saved {eda_path}")
    except Exception as e:
        logging.error(f"Failed to export signal dataset: {e}")

    # Stage 4: Filtering
    logging.info("4]: Applying filters...")
    filtered_dataset = signal_dataset.filter(apply_filters, num_proc=os.cpu_count())

    logging.info(f"Initial sample size: {len(sample_dataset)}")
    logging.info(f"Final filtered size: {len(filtered_dataset)}")

    # we only want to save the clean text, not all the intermediate signals
    # new dataset with just the 'text' column
    # see processed all_docs_with_signals above for inspectability/deep dive
    logging.info("Exporting processed dataset to JSONL...")
    try:
        output_filename = os.path.join(OUTPUT_DIR, "processed_dataset.jsonl")

        final_export_dataset = filtered_dataset.map(
            lambda x: {"text": x["clean_text"]},
            num_proc=os.cpu_count(),
            remove_columns=filtered_dataset.column_names,
        )

        final_export_dataset.to_json(output_filename, lines=True)

        logging.info(f"Successfully saved processed dataset to {output_filename}")
    except Exception as e:
        logging.error(f"Failed to export dataset: {e}")

    # Stage 5: Tokenisation using GPT2
    logging.info("Tokenizing final dataset...")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    def tokenize(batch):
        return tokenizer(
            batch["clean_text"], truncation=True, padding=True, max_length=1024
        )

    final_tokenized_dataset = filtered_dataset.map(
        tokenize, batched=True, batch_size=1000
    )
    logging.info("Pipeline complete.")

    logging.info("Saving tokenized export...")
    try:
        tokenized_path = os.path.join(OUTPUT_DIR, "processed_dataset_tokenized")
        # save binary export with tokens
        final_tokenized_dataset.save_to_disk(tokenized_path)
        logging.info(
            f"Successfully saved tokenized export to {tokenized_path}"
        )
    except Exception as e:
        logging.error(f"Failed to save tokenized export: {e}")

    # Visual outputs in console for peace of mind
    print("\n" + "=" * 50)
    print(f"INSPECTING *PASSED* DOCUMENTS")
    print("=" * 50)
    for i, doc in enumerate(
        filtered_dataset.select(range(min(5, len(filtered_dataset))))
    ):
        print(f"\n--- PASSED DOCUMENT {i+1} ---")
        print(f"ORIGINAL TEXT (START): {doc['text'][:400]}...")
        print(f"CLEAN TEXT (START): {doc['clean_text'][:400]}...")
        print(
            f"SIGNALS: {{"
            f"'language': '{doc['language']}', "
            f"'lang_score': {doc['language_score']:.2f}, "
            f"'word_count': {doc['word_count']}, "
            f"'alnum_word_ratio': {doc['alnum_word_ratio']:.2f}, "
            f"'mean_word_length': {doc['mean_word_length']:.2f}, "
            f"'pii_hits': {doc['pii_hits']}, "
            f"'toxicity': {doc['toxicity_score']:.2f}"
            f"}}"
        )

    print("\n" + "=" * 50)
    print("INSPECTING 5 *FAILED* DOCUMENTS")
    print("=" * 50)
    failed_count = 0
    for doc in signal_dataset:
        if not apply_filters(doc):
            failed_count += 1
            print(f"\n--- FAILED DOCUMENT {failed_count} ---")
            print(f"ORIGINAL TEXT (START): {doc['text'][:400]}...")
            print(
                f"SIGNALS: {{"
                f"'language': '{doc['language']}', "
                f"'lang_score': {doc['language_score']:.2f}, "
                f"'word_count': {doc['word_count']}, "
                f"'pii_hits': {doc['pii_hits']}, "
                f"'toxicity': {doc['toxicity_score']:.2f}"
                f"}}"
            )
            if failed_count >= 5:
                break
