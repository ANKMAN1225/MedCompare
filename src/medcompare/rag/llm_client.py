import time
import logging
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """Raised when answer generation cannot be performed safely."""


class LLMClient:
    """A client wrapper for generating responses using Google Gemini API."""

    DEFAULT_PRIORITY_MODELS = (
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-flash-lite-latest",
        "gemini-flash-latest",
    )

    def __init__(self, api_key: str | None, model_name: str = "gemini-2.5-flash"):
        self.api_key = api_key
        self.model_name = model_name
        self.client = genai.Client(
            api_key=self.api_key,
            http_options={"timeout": 20000}
        ) if self.api_key else None

        if not self.client:
            logger.warning("No GEMINI_API_KEY provided. Answer-generation endpoints are disabled.")

    def generate(
        self,
        prompt: str,
        max_tokens: int = 4096,
        temperature: float = 0.2,
        response_mime_type: str | None = None,
        min_chars: int = 20,
    ) -> str:
        """Generate a response using the configured LLM with fast retries and model failover."""
        if not self.client:
            raise LLMUnavailableError(
                "GEMINI_API_KEY is not configured. Add a free-tier Gemini API key to your "
                "local .env file before requesting generated answers."
            )

        candidates = [self.model_name]
        for fallback in self.DEFAULT_PRIORITY_MODELS:
            if fallback not in candidates:
                candidates.append(fallback)

        config_kwargs: dict[str, object] = {
            "max_output_tokens": max_tokens,
            "temperature": temperature,
        }
        if response_mime_type:
            config_kwargs["response_mime_type"] = response_mime_type

        last_error = None
        for idx, model in enumerate(candidates):
            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                text = response.text
                if text and len(text.strip()) >= min_chars:
                    return text.strip()
                logger.warning(
                    "Model '%s' returned short response (%d chars). Trying next model.",
                    model, len(text or ""),
                )
            except Exception as exc:
                last_error = exc
                err_msg = str(exc)
                logger.warning("Model '%s' failed: %s. Moving to next candidate.", model, err_msg[:120])
                if idx < len(candidates) - 1 and ("429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg):
                    time.sleep(0.4)
                continue

        logger.exception("Gemini answer generation failed after all model failovers.")
        raise LLMUnavailableError(
            "Gemini is currently experiencing temporary high demand on the free tier. "
            "Please wait a few seconds and try again."
        ) from last_error
