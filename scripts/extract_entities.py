import argparse
import logging
from medcompare.nlp.pipeline import NLPExtractionPipeline

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Run Phase 3 NLP Extraction on cleaned drug labels.")
    parser.add_argument(
        "--input", 
        default="data/processed/us/chunks.jsonl",
        help="Path to the input chunks JSONL file."
    )
    parser.add_argument(
        "--output", 
        default="data/processed/us/extracted_relations.jsonl",
        help="Path to the output extracted relations JSONL file."
    )
    parser.add_argument(
        "--model", 
        default="en_core_sci_sm",
        help="Name of the spaCy/scispaCy model to use."
    )
    parser.add_argument(
        "--limit", 
        type=int, 
        default=None,
        help="Limit the number of chunks to process (useful for testing)."
    )

    args = parser.parse_args()

    logger.info(f"Starting NLP Extraction Pipeline")
    logger.info(f"Input: {args.input}")
    logger.info(f"Output: {args.output}")
    if args.limit:
        logger.info(f"Limit: {args.limit} chunks")

    try:
        pipeline = NLPExtractionPipeline(model_name=args.model)
        pipeline.process_file(
            input_file=args.input,
            output_file=args.output,
            limit=args.limit
        )
        logger.info("Extraction completed successfully.")
    except Exception as e:
        logger.error(f"Failed during extraction: {e}")
        raise

if __name__ == "__main__":
    main()
