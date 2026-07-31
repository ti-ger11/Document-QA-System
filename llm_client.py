import os
import logging

# Optional dependencies imported lazily so requirements can be minimal if a provider isn't used
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


def generate(prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> str:
    """
    Generate text for `prompt` using the provider selected by LLM_PROVIDER.
    Supported providers: openai, ollama (local). Default: openai.
    """
    if LLM_PROVIDER == "openai":
        try:
            import openai
        except Exception as e:
            raise RuntimeError("openai package is not installed") from e
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set in environment")
        openai.api_key = OPENAI_API_KEY
        # Use ChatCompletion for modern models
        resp = openai.ChatCompletion.create(
            model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return resp.choices[0].message.content.strip()
    elif LLM_PROVIDER == "ollama":
        # Best-effort local Ollama call via HTTP API; keep optional
        try:
            import requests
        except Exception as e:
            raise RuntimeError("requests package is required for Ollama usage") from e
        # Minimal local Ollama HTTP usage - may need adjustment to match local Ollama API.
        ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
        model = os.getenv("OLLAMA_MODEL", "mistral")
        payload = {"model": model, "prompt": prompt}
        resp = requests.post(ollama_url, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        # The exact response shape varies by Ollama version; try a couple of common keys
        return data.get("text") or data.get("result") or str(data)
    else:
        raise RuntimeError(f"Unsupported LLM_PROVIDER: {LLM_PROVIDER}")
