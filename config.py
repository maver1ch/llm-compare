"""Basic configuration for the comparison_app project.

Loads environment variables and exposes GEMINI_API_KEY required by
llm_comparator. Other keys from the original pipeline are optional here.
"""

from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()

# Required for Gemini comparator
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing. Please create a .env with GEMINI_API_KEY=<your_key>.")

# Optional leftovers (not required by comparison_app)
MATHPIX_APP_ID = os.getenv("MATHPIX_APP_ID")
MATHPIX_APP_KEY = os.getenv("MATHPIX_APP_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")