import logging
from mainpipe.pipeline import main

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.error(f"Pipeline failed: {e}", exc_info=True)
        exit(1)