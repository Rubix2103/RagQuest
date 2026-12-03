import os
import time
import json
import logging
from typing import List, Dict, Any, Generator, Optional
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

class GeminiLLMClient:
    """
    Client for Google Gemini LLM API (gemini-3.8-flash).
    Supports deterministic temperature, low-latency streaming, and structured output.
    """
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-3.8-flash",
        temperature: float = 0.1
    ):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.model_name = model_name
        self.fallback_models = [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.7-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash"
        ]
        self.temperature = temperature
        self.client = None
        self._init_client()

    def _init_client(self):
        if self.api_key:
            try:
                self.client = genai.Client(
                    api_key=self.api_key,
                    http_options=types.HttpOptions(timeout=25000)
                )
                logger.info(f"Initialized Gemini LLM Client with model {self.model_name}")
            except Exception as e:
                logger.error(f"Failed to initialize Gemini Client: {e}")
                self.client = None
        else:
            logger.warning("No Gemini API key found for LLM generation.")

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None
    ) -> str:
        if not self.client:
            return "Error: Gemini API key is not configured or client is unavailable."

        temp = temperature if temperature is not None else self.temperature

        config = types.GenerateContentConfig(
            temperature=temp,
            top_p=0.95,
        )
        if system_instruction:
            config.system_instruction = system_instruction

        models_to_try = [self.model_name] + [m for m in self.fallback_models if m != self.model_name]
        last_err = ""
        for target_model in models_to_try:
            max_retries = 2
            for attempt in range(max_retries):
                try:
                    res = self.client.models.generate_content(
                        model=target_model,
                        contents=prompt,
                        config=config
                    )
                    if target_model != self.model_name:
                        logger.info(f"Promoted working fallback model '{target_model}' as active model.")
                        self.model_name = target_model
                    return res.text or ""
                except Exception as e:
                    err_str = str(e)
                    last_err = err_str
                    if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str):
                        # Quota exhausted on this model: immediately promote fallback & skip retries
                        logger.warning(f"Quota exhausted on {target_model}. Switching to next model.")
                        break
                    if ("503" in err_str or "UNAVAILABLE" in err_str):
                        if attempt < max_retries - 1:
                            wait_sec = 0.8 * (attempt + 1)
                            logger.warning(f"Transient error on {target_model} (attempt {attempt+1}/{max_retries}): {e}. Retrying in {wait_sec}s...")
                            time.sleep(wait_sec)
                            continue
                        else:
                            logger.warning(f"{target_model} unavailable after retries. Falling back to next model...")
                            break
                    logger.error(f"Gemini generate error on {target_model}: {e}")
                    return f"Error during generation: {err_str}"
        return f"Error during generation: {last_err}"

    def generate_stream(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None
    ) -> Generator[str, None, None]:
        """
        Streams generated tokens chunk-by-chunk for low-latency conversational UX.
        """
        if not self.client:
            yield "Error: Gemini API key is not configured. Please set GEMINI_API_KEY in your environment."
            return

        temp = temperature if temperature is not None else self.temperature

        config = types.GenerateContentConfig(
            temperature=temp,
            top_p=0.95,
        )
        if system_instruction:
            config.system_instruction = system_instruction

        models_to_try = [self.model_name] + [m for m in self.fallback_models if m != self.model_name]
        last_err = ""
        for target_model in models_to_try:
            max_retries = 2
            for attempt in range(max_retries):
                try:
                    response_stream = self.client.models.generate_content_stream(
                        model=target_model,
                        contents=prompt,
                        config=config
                    )
                    if target_model != self.model_name:
                        logger.info(f"Promoted working fallback model '{target_model}' as active model.")
                        self.model_name = target_model
                    for chunk in response_stream:
                        if chunk.text:
                            yield chunk.text
                    return
                except Exception as e:
                    err_str = str(e)
                    last_err = err_str
                    if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str):
                        logger.warning(f"Quota exhausted on {target_model}. Switching to next model.")
                        break
                    if ("503" in err_str or "UNAVAILABLE" in err_str):
                        if attempt < max_retries - 1:
                            wait_sec = 0.8 * (attempt + 1)
                            logger.warning(f"Transient streaming error on {target_model} (attempt {attempt+1}/{max_retries}): {e}. Retrying in {wait_sec}s...")
                            time.sleep(wait_sec)
                            continue
                        else:
                            logger.warning(f"{target_model} streaming unavailable. Falling back to next model...")
                            break
                    logger.error(f"Gemini streaming error on {target_model}: {e}")
                    yield f"\n[Streaming error: {err_str}]"
                    return
        yield f"\n[Streaming error: {last_err}]"
