
import os
from dotenv import load_dotenv
from deepeval.models import GeminiModel

load_dotenv()


def get_deepeval_model():
    """
    Configure Gemini as the LLM judge for DeepEval.
    """

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY not found. Please check your .env file."
        )

    model = GeminiModel(
        model="gemini-3.5-flash-lite",
        api_key=api_key
    )

    return model
