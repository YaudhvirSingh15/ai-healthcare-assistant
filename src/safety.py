EMERGENCY_WORDS = ["chest pain", "suicide", "can't breathe", "heart attack", "overdose"]

DISCLAIMER = "This is for information only and is not medical advice. Please consult a doctor."

def is_emergency(text: str) -> bool:
    text = text.lower()
    return any(word in text for word in EMERGENCY_WORDS)