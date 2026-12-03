# imports
import re
import time
import unicodedata
from pathlib import Path

import pymupdf

from src.config import settings
from src.logger import logger


# function to clean the text
def clean_text(text: str) -> str:
    """
    Clean CV text by normalizing unicode, removing invisible characters,
    stripping PII (emails, URLs, phone numbers), and normalizing whitespace.
    """
    # 1. Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # 2. Remove invisible control characters (preserve newlines and tabs)
    text = "".join(
        char for char in text if char in "\n\t" or unicodedata.category(char)[0] != "C"
    )

    # 3. Remove emails
    text = re.sub(r"\S+@\S+\.\S+", " ", text)

    # 4. Remove URLs and profile links
    text = re.sub(
        r"https?://\S+|www\.\S+|linkedin\.com/\S+|github\.com/\S+",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    # 5. Remove phone numbers
    text = re.sub(r"\+?\d[\d\s\-()]{7,}\d", " ", text)

    # 6. Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# main class
class PDFParser:
    def __init__(
        self,
        max_pages=settings.max_pages,
        min_words=settings.min_words,
        allowed_extension=settings.allowed_extension,
    ):
        self.max_pages = max_pages
        self.min_words = min_words
        self.allowed_extension = allowed_extension

    def _validate_extension(self, filename: str) -> None:
        if Path(filename).suffix.lower() != self.allowed_extension:
            raise ValueError(f"File must be {self.allowed_extension} only!")

    def parse(self, file_bytes: bytes, filename: str) -> str:
        # validating file type
        self._validate_extension(filename)
        # reading file
        try:
            start = time.perf_counter()
            with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
                # validating file pages
                n_pages = len(doc)
                if n_pages == 0:
                    raise ValueError("file can not be empty!!")
                if n_pages > self.max_pages:
                    raise ValueError(f"PDF cannot exceed {self.max_pages} pages.")

                text_list = []
                total_words = 0
                # text extraction and cleaning
                for page in doc:
                    text = page.get_text()
                    text = clean_text(text=text)
                    total_words += len(text.split())
                    text_list.append(text)
                if total_words < self.min_words:
                    raise ValueError("there is an error reading pdf (empty or scanned)")
                end = time.perf_counter()
                latency_ms = (end - start) * 1000
                logger.info(f"Latency of parsing: {latency_ms:.2f} ms")
                return "\n".join(text_list)
        except (pymupdf.FileDataError, RuntimeError) as e:
            raise ValueError("Invalid or corrupted PDF file.") from e
