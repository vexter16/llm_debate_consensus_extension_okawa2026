"""Small standard-library adapters. Explicit requests; no automatic model fallback."""
import json
import time
from urllib import request, error, parse
from .experiment import PROVIDERS


class ProviderError(Exception):
    def __init__(self, message, retryable=False, retry_after=0, usage_unknown=True):
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after
        self.usage_unknown = usage_unknown


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward a credential to a redirected host.
        return None


def build_request(config, prompt, key):
    kind = PROVIDERS[config["provider"]]["kind"]
    base = config["base_url"]
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if kind == "gemini":
        model = config["model"].removeprefix("models/")
        url = f"{base}/models/{parse.quote(model, safe='')}:generateContent"
        headers["x-goog-api-key"] = key
        generation = {"maxOutputTokens": config["max_output_tokens"]}
        if config["send_temperature"]:
            generation["temperature"] = config["temperature"]
        if config["disable_thinking"]:
            generation["thinkingConfig"] = {"thinkingBudget": 0}
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": generation}
    elif kind == "anthropic":
        url = base + "/messages"
        headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
        body = {"model": config["model"], "max_tokens": config["max_output_tokens"], "messages": [{"role": "user", "content": prompt}]}
        if config["send_temperature"]:
            body["temperature"] = config["temperature"]
    else:
        url = base + "/chat/completions"
        if key:
            headers["Authorization"] = "Bearer " + key
        body = {"model": config["model"], "messages": [{"role": "user", "content": prompt}], config["output_token_field"]: config["max_output_tokens"]}
        if config["send_temperature"]:
            body["temperature"] = config["temperature"]
        if config["bias"]:
            body["logit_bias"] = {str(config["bias_token_id"]): config["bias"]}
    return url, headers, body


def normalize_response(config, data):
    kind = PROVIDERS[config["provider"]]["kind"]
    if kind == "gemini":
        candidates = data.get("candidates") or []
        if not candidates:
            raise ProviderError("Gemini returned no candidate (blocked or empty response). No vote was recorded.", usage_unknown=True)
        candidate = candidates[0]
        raw = "".join(p.get("text", "") for p in candidate.get("content", {}).get("parts", []) if not p.get("thought"))
        usage = data.get("usageMetadata", {})
        input_tokens = usage.get("promptTokenCount")
        output_tokens = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0) if usage else None
        finish = candidate.get("finishReason", "unknown")
        model = data.get("modelVersion", config["model"])
        rid = data.get("responseId")
    elif kind == "anthropic":
        raw = "".join(p.get("text", "") for p in data.get("content", []) if p.get("type") == "text")
        usage = data.get("usage", {})
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        finish, model, rid = data.get("stop_reason", "unknown"), data.get("model", config["model"]), data.get("id")
    else:
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("The endpoint returned no choices. No vote was recorded.")
        message = choices[0].get("message", {})
        raw = message.get("content") or ""
        if isinstance(raw, list):
            raw = "".join(p.get("text", "") for p in raw if isinstance(p, dict))
        if not isinstance(raw, str):
            raise ProviderError("The endpoint returned an unsupported content format.")
        usage = data.get("usage", {})
        input_tokens, output_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
        finish, model, rid = choices[0].get("finish_reason", "unknown"), data.get("model", config["model"]), data.get("id")
    for n in (input_tokens, output_tokens):
        if n is not None and (not isinstance(n, int) or n < 0):
            raise ProviderError("Endpoint reported invalid token usage.")
    return {"raw": raw, "input_tokens": input_tokens, "output_tokens": output_tokens, "finish_reason": finish, "served_model": model, "served_provider": data.get("provider", config["provider"]), "request_id": rid, "usage_unknown": input_tokens is None or output_tokens is None}


def generate(config, prompt, key, transport=None):
    url, headers, body = build_request(config, prompt, key)
    start = time.monotonic()
    if transport:
        data = transport(url, headers, body)
    else:
        req = request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with request.build_opener(NoRedirect).open(req, timeout=60) as response:
                data = json.loads(response.read(2_000_000))
        except error.HTTPError as exc:
            details = exc.read(3000).decode("utf-8", errors="replace")
            try:
                obj = json.loads(details)
                err = obj.get("error", {})
                details = err.get("message", details) if isinstance(err, dict) else str(err)
            except ValueError:
                pass
            details = str(details).replace(key, "[redacted]") if key else str(details)
            hint = " Check the model ID, endpoint, and required parameters; unsupported controls are never silently dropped." if exc.code == 400 else ""
            if exc.code in (401, 403):
                hint = " Check this provider's API key, permissions, and billing. ChatGPT Plus is separate from API access."
            try:
                retry_after = min(120, max(0, float(exc.headers.get("Retry-After", 0))))
            except (ValueError, TypeError):
                retry_after = 0
            raise ProviderError(f"Provider HTTP {exc.code}: {details[:800]}.{hint}", exc.code in (429, 500, 502, 503, 504), retry_after, exc.code >= 500) from None
        except (error.URLError, TimeoutError, OSError) as exc:
            # A timeout can occur after inference. Pause; don't assume the call was free.
            raise ProviderError("Connection failed or timed out. The provider may have processed this request. Check provider usage before resuming; this pending decision has no recorded vote.") from None
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ProviderError("Endpoint returned invalid JSON. No vote was recorded.") from None
    result = normalize_response(config, data)
    result["latency_ms"] = round((time.monotonic()-start)*1000, 2)
    return result


def cost_of(config, result):
    if result.get("input_tokens") is None or result.get("output_tokens") is None:
        return None
    return (result["input_tokens"]*config["input_price"] + result["output_tokens"]*config["output_price"])/1_000_000


def reserve_cost(config, prompt):
    # Conservative byte-based input estimate + chat overhead; provider billing is authoritative.
    return ((len(prompt.encode("utf-8"))+1024)*config["input_price"] + config["max_output_tokens"]*config["output_price"])/1_000_000
