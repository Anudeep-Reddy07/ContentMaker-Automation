"""Gemini Developer API wire format. Credentials only travel in the header."""

import os

import httpx

BASE = "https://generativelanguage.googleapis.com/v1beta"
FREE_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)


def headers():
    return {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}


async def available(client):
    response = await client.get(
        BASE + "/models", params={"pageSize": 1000}, headers=headers(), timeout=20
    )
    response.raise_for_status()
    return [
        r["name"].removeprefix("models/")
        for r in response.json()["models"]
        if "generateContent" in r.get("supportedGenerationMethods", [])
    ]


def thinking_level(model, task):
    # Use a small share of the existing completion budget on planning.
    if model == "gemini-3.8-flash" or (
        model == "gemini-3.1-flash-lite" and task in {"AudienceStory", "EvidenceDraft", "BeatEdits"}
    ):
        return "low"
    return "minimal"


async def generate(client, model, system, user, spec, cap, *, thinking):
    def inline(value):
        if isinstance(value, list):
            return [inline(v) for v in value]
        if isinstance(value, dict):
            if "$ref" in value:
                return inline(spec["$defs"][value["$ref"].split("/")[-1]])
            return {k: inline(v) for k, v in value.items() if k not in {"$defs", "default"}}
        return value

    response = await client.post(
        f"{BASE}/models/{model}:generateContent",
        headers=headers(),
        json={
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": inline(spec),
                "maxOutputTokens": cap,
                "thinkingConfig": {"thinkingLevel": thinking},
            },
        },
        timeout=httpx.Timeout(90, connect=15),
    )
    try:
        raw = response.json()
        usage = raw.get("usageMetadata", {})
        result = {
            "usage": {
                "total_tokens": usage.get("totalTokenCount"),
                "prompt_tokens": usage.get("promptTokenCount"),
                "completion_tokens": usage.get("candidatesTokenCount"),
                "thinking_tokens": usage.get("thoughtsTokenCount"),
            }
        }
        if not response.is_success:
            reason = str(raw.get("error", {}).get("message", "")).lower()
            result["error"] = {
                "code": next(
                    (
                        x
                        for x in [
                            "high demand",
                            "overloaded",
                            "unavailable",
                            "quota",
                            "thinking",
                            "schema",
                            "unsupported",
                            "location",
                            "billing",
                            "permission",
                        ]
                        if x in reason
                    ),
                    response.status_code,
                )
            }
        else:
            item = next(iter(raw.get("candidates", [])), {})
            reason = item.get("finishReason")
            parts = item.get("content", {}).get("parts", [])
            text = "".join(p["text"] for p in parts if "text" in p and not p.get("thought"))
            result["choices"] = [
                dict(
                    finish_reason="length" if reason == "MAX_TOKENS" else reason,
                    message={"content": text if reason == "STOP" else None},
                )
            ]
    except (ValueError, TypeError, AttributeError, KeyError):
        result = {}
    return httpx.Response(
        response.status_code,
        json=result,
        headers={"retry-after": response.headers.get("retry-after", "2")},
    )
