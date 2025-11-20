# Mainpipe: Maincode take-home

> **Project Report:** > A detailed analysis of the architecture, design decisions and performance metrics is available in the included PDF report:  
> **fred_takehome.pdf**

## Quick Start

The easiest way to run the project is via the provided `Makefile`.

**Prerequisites: Docker installed and running.**

### Commands

**1] Build the Docker image:**
```bash
make build
```

**2] Run a test for 10 documents:** 

This is useful for quickly verifying the pipeline functionality without the wait. **I suggest to do that first**.

```bash
make test
```

**3] Run the pipeline (Default: 10,000 documents):**

This will download the dataset, models, calculate signals, filter content, and tokenise the output. Note: The sequential ML inference stages (Toxicity & PII) may take a while on a standard laptop due to local resource constraints.

```bash
make run
```
## Repository Structure

```

├── mainpipe/               # Main Python package
│   ├── pipeline.py         # Orchestration logic (Hybrid Parallel/Sequential)
│   ├── signals.py          # Feature extraction (Trafilatura, FastText, Presidio, Detoxify)
│   └── filters.py          # Heuristic thresholds and filtering logic
├── output/                 # Generated artifacts (created at runtime)
├── Dockerfile              # Container definition with compiled dependencies
├── Makefile                # Makefile
├── requirements.txt        # Python dependencies (pinned versions)
├── run.py                  # Application entrypoint
└── fred_takehome.pdf       # Report
```

## Outputs

After running make run, the output/ directory will contain:
- `processed_dataset.jsonl`: final text dataset.
- `all_docs_with_signals.jsonl`: an unfiltered dataset containing all input documents with their calculated scores (useful for deep dive).
- `processed_dataset_tokenized/`: final dataset saved in binary format if necessary

