import yaml
from src.data_loader import load_data
from src.preprocess import clean_data, transform_data
from src.logger import get_logger

logger = get_logger()

def run_pipeline():

    logger.info("Starting pipeline")

    with open("config/config.yaml") as f:
        config = yaml.safe_load(f)

    raw_path = config["data"]["raw_path"]
    processed_path = config["data"]["processed_path"]

    numeric_cols = config["features"]["numeric"]
    categorical_cols = config["features"]["categorical"]

    df = load_data(raw_path)
    logger.info("Data loaded")

    df = clean_data(df, numeric_cols, categorical_cols)
    logger.info("Data cleaned")

    df = transform_data(df, numeric_cols, categorical_cols)
    logger.info("Data transformed")

    df.to_csv(processed_path, index=False)

    logger.info("Pipeline finished")