import hashlib

def md5_hex(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()
