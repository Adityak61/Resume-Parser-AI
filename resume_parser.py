# resume_parser.py
# This file handles reading a PDF resume and extracting its text.
# We also extract basic information like name, email, and phone number.

import re
import PyPDF2


# ─────────────────────────────────────────────────────────────
# PDF TEXT EXTRACTION
# ─────────────────────────────────────────────────────────────

def extract_text_from_pdf(file):
    """
    Extract all text from an uploaded PDF file.

    How it works:
    - PyPDF2 reads the PDF page by page.
    - We loop through every page and grab its text.
    - All pages are combined into one big string.

    Args:
        file: A file-like object (from st.file_uploader or open()).

    Returns:
        str: The full text extracted from the PDF.
             Returns empty string if extraction fails.
    """
    try:
        # Create a PDF reader object
        pdf_reader = PyPDF2.PdfReader(file)

        full_text = ""  # We'll build up the text here

        # Loop through every page in the PDF
        for page_number in range(len(pdf_reader.pages)):
            page = pdf_reader.pages[page_number]

            # Extract text from this page and add it to our result
            page_text = page.extract_text()

            if page_text:  # Some pages might be empty or image-only
                full_text += page_text + "\n"

        return full_text.strip()

    except Exception as e:
        # If anything goes wrong, return an empty string
        # The caller is responsible for checking if the result is empty
        print(f"Error reading PDF: {e}")
        return ""


def extract_text_from_txt(file):
    """
    Extract text from a plain .txt file.
    Useful for testing without a real PDF.

    Args:
        file: A file-like object.

    Returns:
        str: The text content of the file.
    """
    try:
        content = file.read()
        # Decode bytes to string if necessary
        if isinstance(content, bytes):
            content = content.decode("utf-8", errors="ignore")
        return content.strip()
    except Exception as e:
        print(f"Error reading text file: {e}")
        return ""


# ─────────────────────────────────────────────────────────────
# INFORMATION EXTRACTION FUNCTIONS
# ─────────────────────────────────────────────────────────────

def extract_email(text):
    """
    Extract an email address from the text using a regular expression.

    Regex explanation:
        [a-zA-Z0-9._%+-]+   → one or more valid email characters
        @                   → the @ symbol
        [a-zA-Z0-9.-]+      → domain name
        \.                  → a literal dot
        [a-zA-Z]{2,}        → top-level domain (com, org, in, etc.)

    Args:
        text (str): Resume text.

    Returns:
        str: The first email found, or "Not found" if none.
    """
    if not text:
        return "Not found"

    # This pattern matches most standard email addresses
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    matches = re.findall(email_pattern, text)

    if matches:
        return matches[0]  # Return the first email found
    return "Not found"


def extract_phone(text):
    """
    Extract a phone number from the text.

    We handle common formats:
        - +91 98765 43210   (Indian with country code)
        - 9876543210        (10-digit Indian)
        - +1-800-555-0100   (US format)
        - (555) 123-4567    (US with parentheses)
        - 555-123-4567      (US with dashes)

    Args:
        text (str): Resume text.

    Returns:
        str: The first phone number found, or "Not found" if none.
    """
    if not text:
        return "Not found"

    # This regex pattern covers most common phone formats
    phone_pattern = r'(\+?\d[\d\s\-().]{8,}\d)'
    matches = re.findall(phone_pattern, text)

    if matches:
        # Clean up the matched number (remove extra spaces)
        phone = matches[0].strip()
        return phone
    return "Not found"


def extract_name(text):
    """
    Extract the candidate's name from the resume text.

    ⚠️ BEGINNER NOTE:
    This is a simplified approach. We assume the first non-empty line
    of the resume is the person's name — which is true for most
    well-formatted resumes.

    For a more accurate approach, you would use spaCy's Named Entity
    Recognition (NER) which can identify PERSON entities in text.
    That's a more advanced technique covered in spaCy's documentation.

    Args:
        text (str): Resume text.

    Returns:
        str: The extracted name, or "Not found" if unable to detect.
    """
    if not text:
        return "Not found"

    lines = text.strip().split('\n')

    for line in lines:
        line = line.strip()

        # Skip empty lines
        if not line:
            continue

        # Skip lines that look like emails or phone numbers
        if '@' in line or re.search(r'\d{5,}', line):
            continue

        # Skip lines that are too long (likely a sentence, not a name)
        if len(line) > 50:
            continue

        # Skip lines with common header keywords
        skip_keywords = [
            'resume', 'curriculum', 'vitae', 'cv', 'profile',
            'objective', 'summary', 'address', 'linkedin', 'github'
        ]
        if any(keyword in line.lower() for keyword in skip_keywords):
            continue

        # The first line that passes all checks is likely the name
        # Clean it up — keep only letters and spaces
        name = re.sub(r'[^a-zA-Z\s]', '', line).strip()

        if len(name) > 2:  # Must be at least 3 characters
            return name

    return "Not found"
