from typing import Any, Dict, List, Optional, Tuple, Union
from functools import lru_cache
import os

class LLMResponse:
    def __init__(self, text: str, status: str = "incomplete", logits=None):
        self.text = text
        self.status = status
        self.logits = logits

    def __call__(self, *args, **kwds):
        return self.text

# -------------------------
# Message normalization
# -------------------------
def normalize_messages(
    inp: Union[str, Dict, List],
    is_gemini: bool = False
) -> List[Dict]:
    if isinstance(inp, list):
        messages = inp
    elif isinstance(inp, dict):
        messages = [inp]
    else:
        messages = [{"role": "user", "content": inp}]

    if not is_gemini: return messages
    # Gemini wrapping
    gemini_messages: List[Dict] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        gemini_role = "model" if role == "assistant" else "user"
        gemini_messages.append({"role": gemini_role,"parts": [{"text": content}]})
    return gemini_messages


# -------------------------
# Clients
# -------------------------
@lru_cache(maxsize=None)
def get_openai_client(base_url: Optional[str] = None):
    from openai import OpenAI
    if base_url is None: return OpenAI()
    return OpenAI(api_key="EMPTY", base_url=base_url)


@lru_cache(maxsize=None)
def get_gemini_client():
    from google import genai
    return genai.Client()

@lru_cache(maxsize=None)
def get_qianfan_client(model: str = "ERNIE-4.0-8K"):
    import qianfan
    return qianfan.ChatCompletion(model=model)

# -------------------------
# Main LLM call
# -------------------------
def llm_call(
    model: str,
    input: Union[str, List, Dict],
    temperature: float = None,
    max_tokens: int = 128,
    base_url: Optional[str] = None,
    port: int = 8100,
    **kwargs
) -> LLMResponse:
    model_name_lower = model.lower()
    messages = normalize_messages(input)
    DEBUG_FLAG = int(os.environ.get("DEBUG_FLAG", 0))

    # -------------------------
    # OpenAI GPT (cloud)
    # -------------------------
    if "gpt" in model_name_lower:
        client = get_openai_client()
        r = client.responses.create(
            model=model,
            input=messages,
            temperature=temperature if temperature is not None else None,
            max_output_tokens=max_tokens,
            **kwargs,
        )
        if DEBUG_FLAG: print(f"[DEBUG] {r}")
        return LLMResponse(
            r.output_text.strip() if hasattr(r, "output_text") else "",
            r.status if hasattr(r, "status") else "incomplete",
        )

    # -------------------------
    # Gemini (Google)
    # -------------------------
    elif "gemini" in model_name_lower:
        from google.genai import types
        client = get_gemini_client()
        r = client.models.generate_content(
            model=model,
            contents=input,
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                temperature=temperature if temperature is not None else None,
                max_output_tokens=max_tokens,
                **kwargs,
            ),
        )

        stop_reason = r.candidates[0].finish_reason.name
        if DEBUG_FLAG: print(f"[DEBUG] {r}")
        return LLMResponse(
            r.text.strip() if hasattr(r, "text") else "",
            status="complete" if str(stop_reason).lower() == "stop" else "incomplete",
        )

    # -------------------------
    # Qianfan / ERNIE (Baidu, closed-source)
    # -------------------------
    elif "ernie" in model_name_lower:
        try:
            client = get_qianfan_client(model)
            resp = client.do(model=model, messages=messages)
            output = resp.body.get("result", "")
            if DEBUG_FLAG: print(f"[DEBUG] {resp}")
            return LLMResponse(output.strip(), status="complete")

        except Exception as e:
            if DEBUG_FLAG:
                print(f"[DEBUG][QIANFAN ERROR] {e}")
            return LLMResponse("#ERROR", status="error")

    # -------------------------
    # Local vLLM (OpenAI-compatible)
    # -------------------------
    elif any(
        k in model_name_lower
        for k in [
            "llama",
            "mistral",
            "mixtral",
            "falcon",
            "qwen",
            "deepseek",
            "internlm",
            "glm",
            "baichuan",
            "gemma",
            "dbrx",
            "olmo",
            "phi",
            "tulu",
        ]
    ):
        if base_url is None:
            base_url = f"http://localhost:{port}/v1"

        client = get_openai_client(base_url)
        data_package = {
            "model": model,
            "input": messages,
            "temperature": temperature if temperature is not None else None,
            "max_output_tokens": max_tokens,
            }
        r = client.responses.create(**data_package,**kwargs)
        try:
            output_text = "".join(
                c.text
                for c in r.output[0].content
                if c.type == "output_text"
            )
        except Exception:
            output_text = ""

        if DEBUG_FLAG: print(f"[DEBUG] {r}")
        return LLMResponse(
            output_text.strip(),
            r.status if hasattr(r, "status") else "incomplete",
            )

    else:
        raise ValueError(f"Unsupported model: {model}")
