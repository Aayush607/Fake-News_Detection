import re

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)      # URLs
    text = re.sub(r"<.*?>", " ", text)                  # HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)               # numbers, punctuation, symbols
    text = re.sub(r"\s+", " ", text).strip()
    return text
