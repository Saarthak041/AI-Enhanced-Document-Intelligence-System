"""
Unified LLM Client for the Agentic RAG System.
Provides a single call_llm() interface that routes to Gemini or HuggingFace APIs.
Used by all agent nodes (orchestrator, critic, refiner, generator).
"""

import os
import httpx


def call_llm(
    prompt: str,
    api_key: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    system_prompt: str | None = None,
) -> str:
    """
    Send a prompt to an LLM and return the text response.
    
    Auto-detects the API backend:
      - If api_key starts with 'AIzaSy' -> Google Gemini API
      - Otherwise -> HuggingFace Inference API
      - Falls back through multiple providers on failure
    
    Args:
        prompt: The user/query prompt to send
        api_key: API key (Gemini or HF token). Falls back to env vars.
        temperature: Sampling temperature (0.0 = deterministic)
        max_tokens: Maximum output tokens
        system_prompt: Optional system prompt prepended to the conversation
        
    Returns:
        The LLM's text response
        
    Raises:
        LLMError: If all API backends fail
    """
    # Resolve API key from argument or environment
    key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("HF_API_KEY")
    
    # Try Gemini first if key looks like a Gemini key
    if key and key.startswith("AIzaSy"):
        result = _call_gemini(prompt, key, temperature, max_tokens, system_prompt)
        if result is not None:
            return result
    
    # Try HuggingFace
    hf_key = None
    if key and not key.startswith("AIzaSy"):
        hf_key = key
    elif not key:
        hf_key = os.getenv("HF_API_KEY")
    
    result = _call_huggingface(prompt, hf_key, temperature, max_tokens, system_prompt)
    if result is not None:
        return result
    
    # All APIs failed
    raise LLMError(
        "All LLM API calls failed. Please provide a valid Gemini API key "
        "(starting with 'AIzaSy') or HuggingFace token in the sidebar."
    )


class LLMError(Exception):
    """Raised when all LLM API backends fail."""
    pass


def _call_gemini(
    prompt: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    system_prompt: str | None,
) -> str | None:
    """Call Google Gemini API. Returns None on failure."""
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
        
        # Build the prompt with optional system instruction
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        
        payload = {
            "contents": [{"parts": [{"text": full_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        
        # Add system instruction if supported
        if system_prompt:
            payload["systemInstruction"] = {
                "parts": [{"text": system_prompt}]
            }
            # Reset full_prompt to just the user prompt since system is separate
            payload["contents"] = [{"parts": [{"text": prompt}]}]
        
        response = httpx.post(url, json=payload, timeout=30.0)
        
        if response.status_code == 200:
            data = response.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return text.strip()
        else:
            print(f"[LLMClient] Gemini error {response.status_code}: {response.text[:200]}")
            return None
            
    except Exception as e:
        print(f"[LLMClient] Gemini exception: {e}")
        return None


def _call_huggingface(
    prompt: str,
    api_key: str | None,
    temperature: float,
    max_tokens: int,
    system_prompt: str | None,
) -> str | None:
    """Call HuggingFace Inference API with model fallback chain. Returns None on failure."""
    
    models = [
        "mistralai/Mistral-7B-Instruct-v0.3",
        "microsoft/Phi-3-mini-4k-instruct",
        "HuggingFaceH4/zephyr-7b-beta",
    ]
    
    if api_key:
        # With auth, try larger models first
        models = [
            "Qwen/Qwen2.5-72B-Instruct",
            "meta-llama/Meta-Llama-3.1-8B-Instruct",
        ] + models
    
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    
    # Build chat-formatted prompt
    sys_text = system_prompt or "You are a helpful assistant."
    formatted = (
        f"<|im_start|>system\n{sys_text}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    
    # Truncate if too long for API
    if len(formatted) > 6000:
        formatted = formatted[:6000] + "\n...(truncated)<|im_end|>\n<|im_start|>assistant\n"
    
    for model in models:
        try:
            url = f"https://api-inference.huggingface.co/models/{model}"
            payload = {
                "inputs": formatted,
                "parameters": {
                    "max_new_tokens": min(max_tokens, 512),
                    "temperature": max(temperature, 0.01),  # HF doesn't accept 0.0
                    "return_full_text": False,
                },
            }
            
            response = httpx.post(url, json=payload, headers=headers, timeout=25.0)
            
            if response.status_code == 200:
                data = response.json()
                text = ""
                if isinstance(data, list) and len(data) > 0:
                    text = data[0].get("generated_text", "")
                elif isinstance(data, dict):
                    text = data.get("generated_text", "")
                
                text = text.replace("<|im_end|>", "").replace("<|im_start|>", "").strip()
                if text and len(text) > 5:
                    return text
                    
            elif response.status_code in (401, 403):
                print(f"[LLMClient] HF {model}: auth required, skipping")
                continue
            elif response.status_code == 503:
                print(f"[LLMClient] HF {model}: loading, skipping")
                continue
            else:
                print(f"[LLMClient] HF {model} error {response.status_code}: {response.text[:100]}")
                continue
                
        except Exception as e:
            print(f"[LLMClient] HF {model} exception: {e}")
            continue
    
    return None
