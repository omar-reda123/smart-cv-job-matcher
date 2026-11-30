# imports
import pymupdf
import pytest

from src.parser import PDFParser, clean_text


# helpers
# 1)function to create pdf files in RAM then converting it into bytes to test on
def make_pdf_bytes(pages: list[str]) -> bytes:
    with pymupdf.open() as doc:
        for text in pages:
            page = doc.new_page()
            page.insert_textbox(page.rect, text)
        return doc.tobytes()


# 2)object from PDFParser created once and used in other test_functions
@pytest.fixture
def parser():
    return PDFParser()


# test cases
def test_clean_text():
    # Arrange
    text = """omar           reda         ali
    
    is 
    a
    kind
    
    
    man
    
    """
    # Act
    cleaned_text = clean_text(text=text)

    # Assert
    assert cleaned_text == "omar reda ali is a kind man"
    
def test_clean_text_pii():
    # Arrange
    text = """
        omar123@gmail.com
        +201224694081
        linkedin.com/in/omar-dev
        https://github.com/omar
        is pleased
    """

    # Act
    cleaned_text = clean_text(text=text)

    # Assert
    assert cleaned_text == "is pleased"

def test_parse_single_page(parser):
    # Arrange
    text = "word " * 35
    pdf_bytes = make_pdf_bytes([text])

    # Act
    parsed_text = parser.parse(file_bytes=pdf_bytes, filename="cv.pdf")

    # Assert
    assert "word" in parsed_text
    assert len(parsed_text.split()) == 35


def test_parse_two_pages(parser):
    # Arrange
    text = ["omar " * 20, "marriage " * 19]
    pdf_bytes = make_pdf_bytes(text)
    # Act
    parsed_text = parser.parse(file_bytes=pdf_bytes, filename="cv.pdf")
    # Assert
    assert "omar" in parsed_text and "marriage" in parsed_text


def test_parse_invalid_extension(parser):
    # Arrange
    filename = "cv.docx"
    # Act and Assert
    with pytest.raises(ValueError, match=r"\.pdf"):
        parser.parse(file_bytes=b"dummy", filename=filename)


def test_parse_too_many_pages(parser):
    # Arrange
    text = ["omar " * 20, "needs " * 8, "marriage " * 19]
    pdf_bytes = make_pdf_bytes(text)
    filename = "cv.pdf"

    # Act and Assert
    with pytest.raises(ValueError, match=r"pages."):
        parser.parse(file_bytes=pdf_bytes, filename=filename)


def test_parse_scanned_or_empty(parser):
    # Arrange
    text = ["omar " * 20]
    pdf_bytes = make_pdf_bytes(text)
    filename = "cv.pdf"

    # Act and Assert
    with pytest.raises(ValueError, match=r"empty"):
        parser.parse(file_bytes=pdf_bytes, filename=filename)


def test_parse_corrupted_pdf(parser):
    # Arrange
    corrupted_bytes = b"not a real pdf file"
    filename = "fake.pdf"

    # Act and Assert
    with pytest.raises(ValueError, match="corrupted"):
        parser.parse(file_bytes=corrupted_bytes, filename=filename)
