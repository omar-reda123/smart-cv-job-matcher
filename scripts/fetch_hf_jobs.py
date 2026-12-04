#I explored the dataset on google colab, notebook:
#shape: (853, 5)
#columns:
    #column0: company_name
    #column1: job_description
    # column2: position_title
    # column3: description_length
    # column4: model_response
#no nulls.
#no duplicates.
#I created a new column called "word_count", counting the words of "job_description", max=3576.
#Very short jobs (< 30 words): 11
#Sample Titles:
    # position_title
    # Retail Sales Associate     9
    # Sales Associate            9
    # Project Manager            7
    # Inventory Clerk            6
    # Systems Administrator      6
    # Web Developer              5
    # Executive Assistant        5
    # Bank Teller                5
    # Data Entry Clerk           5
    # Marketing Specialist       5
    # Supply Chain Analyst       4
    # Real Estate Agent          4
    # Warehouse Manager          4
    # Marketing Intern           4
    # Chief Executive Officer    4
#schema of model_response column:
#Keys frequency across dataset:
    #Core Responsibilities: 853
    #Required Skills: 853
    #Educational Requirements: 853
    #Experience Level: 853
    #Preferred Qualifications: 853
    #Compensation and Benefits: 853
    #medical specialty: 1
    #schedule: 1
    #license/certification: 1 

import json

from datasets import load_dataset

from src.config import BASE_DIR
from src.logger import logger

REPO = "jacob-hugging-face/job-descriptions"
OUTPUT_PATH = BASE_DIR / "data" / "jobs.json"


def main() -> None:
    logger.info("Loading dataset from Hugging Face...")
    ds = load_dataset(REPO, split="train")
    df = ds.to_pandas()

    logger.info(f"Processing {len(df)} job records...")
    df = df.rename(
        columns={
            "position_title": "title",
            "company_name": "company",
            "job_description": "description",
        }
    )

    parsed = df["model_response"].apply(
        lambda x: json.loads(x) if isinstance(x, str) else x
    )
    df["skills"] = parsed.apply(lambda d: d.get("Required Skills") or "")
    df["experience"] = parsed.apply(lambda d: d.get("Experience Level") or "N/A")
    df["url"] = [f"hf://jobs/{i}" for i in range(len(df))]

    cols = ["title", "company", "skills", "experience", "description", "url"]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_json(OUTPUT_PATH, orient="records", force_ascii=False, indent=2)
    logger.info(f"Saved {len(df)} jobs to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()