import os

# Allow importing the Groq client in tests without a real secret.
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
