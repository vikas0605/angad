# token_cost_middleware.py
from langchain.agents.middleware import after_model
from langchain.agents.middleware import AgentState
from langgraph.runtime import Runtime
from typing import Any, Dict, Optional, Tuple, List
import json
import math
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# -------------------------
# Pricing (per 1,000,000 tokens)
# -------------------------
PRICING_PER_1M = {
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "azure/gpt-5": {"input": 1.25, "output": 10.00},
}

def per_token(price_per_1m: float) -> float:
    return price_per_1m / 1_000_000.0

# simple normalizer (keeps your mapping rules)
def normalize_model_label(raw_model_name: Optional[str], response_metadata: Dict[str, Any]) -> str:
    if not raw_model_name:
        raw_model_name = ""
    name = str(raw_model_name).lower()
    provider = ""
    if isinstance(response_metadata, dict):
        provider = (response_metadata.get("model_provider") or response_metadata.get("provider") or "").lower()

    if "gemini" in name or provider == "google_genai" or provider.startswith("google"):
        if "flash" in name or "2.5-flash" in name or "flash" in provider:
            return "gemini-2.5-flash"
        if "2.5" in name or "2.5-pro" in name or "pro" in name:
            return "gemini-2.5-pro"
        return "gemini-2.5-pro"

    if "gpt-5" in name or "gpt5" in name or provider.startswith("azure") or provider == "openai":
        return "azure/gpt-5"

    return name or "unknown"

# parse one message (dataclass-like or dict-like) to extract model & usage
def parse_message_usage(msg: Any) -> Tuple[Optional[str], int, int, int, Dict[str, Any]]:
    """
    Returns (model_raw, input_tokens, output_tokens, total_tokens, response_metadata_dict)
    tokens default to -1 when not present.
    """
    model_raw = None
    input_tokens = -1
    output_tokens = -1
    total_tokens = -1
    resp_meta: Dict[str, Any] = {}

    # helpers to access attributes or dict keys
    def get_attr(o, key, default=None):
        if o is None:
            return default
        v = getattr(o, key, None)
        if v is not None:
            return v
        if isinstance(o, dict):
            return o.get(key, default)
        return default

    # response_metadata may live on the message object
    resp_meta = get_attr(msg, "response_metadata", {}) or {}
    if not isinstance(resp_meta, dict):
        resp_meta = {}

    # try raw model name from common places
    for k in ("model_name", "model", "model_id", "modelName"):
        cand = resp_meta.get(k)
        if cand:
            model_raw = cand
            break
    if model_raw is None:
        # top-level fallback on the message
        model_raw = get_attr(msg, "model", None) or get_attr(msg, "model_name", None) or get_attr(msg, "model_id", None)

    # usage may be on the message as usage_metadata or inside response_metadata under several keys
    usage_meta = get_attr(msg, "usage_metadata", {}) or {}
    if not usage_meta:
        usage_meta = resp_meta.get("usage") or resp_meta.get("usage_metadata") or resp_meta.get("token_usage") or {}
    if not isinstance(usage_meta, dict):
        usage_meta = {}

    # straightforward extraction (be permissive)
    try:
        # LangChain style
        if "input_tokens" in usage_meta or "output_tokens" in usage_meta or "total_tokens" in usage_meta:
            if "input_tokens" in usage_meta:
                input_tokens = int(usage_meta.get("input_tokens", input_tokens) or input_tokens)
            if "output_tokens" in usage_meta:
                output_tokens = int(usage_meta.get("output_tokens", output_tokens) or output_tokens)
            if "total_tokens" in usage_meta:
                total_tokens = int(usage_meta.get("total_tokens", total_tokens) or total_tokens)

        # OpenAI style (prompt/completion)
        if (input_tokens < 0 or output_tokens < 0) and ("prompt_tokens" in usage_meta or "completion_tokens" in usage_meta):
            if "prompt_tokens" in usage_meta:
                input_tokens = int(usage_meta.get("prompt_tokens", input_tokens) or input_tokens)
            if "completion_tokens" in usage_meta:
                output_tokens = int(usage_meta.get("completion_tokens", output_tokens) or output_tokens)
            if "total_tokens" in usage_meta:
                total_tokens = int(usage_meta.get("total_tokens", total_tokens) or total_tokens)

        # nested token_usage dict
        nested = usage_meta.get("token_usage") if isinstance(usage_meta.get("token_usage"), dict) else None
        if nested:
            if input_tokens < 0 and "prompt_tokens" in nested:
                input_tokens = int(nested.get("prompt_tokens", input_tokens) or input_tokens)
            if output_tokens < 0 and "completion_tokens" in nested:
                output_tokens = int(nested.get("completion_tokens", output_tokens) or output_tokens)
            if total_tokens < 0 and "total_tokens" in nested:
                total_tokens = int(nested.get("total_tokens", total_tokens) or total_tokens)

        # compute total if needed
        if total_tokens < 0 and input_tokens >= 0 and output_tokens >= 0:
            total_tokens = input_tokens + output_tokens
    except Exception as e:
        logger.debug("parse_message_usage: error parsing tokens: %s", e)

    # normalize model_raw to string when present
    if model_raw is not None:
        try:
            model_raw = str(model_raw)
        except Exception:
            model_raw = repr(model_raw)

    return model_raw, input_tokens, output_tokens, total_tokens, resp_meta

# fallback token estimate (unchanged)
def fallback_token_estimate(messages: Any) -> int:
    try:
        all_text = ""
        for m in messages:
            c = getattr(m, "content", None) or (m.get("content") if isinstance(m, dict) else None)
            if c:
                all_text += " " + str(c)
        words = len(all_text.split())
        return math.ceil(words / 0.75) if words > 0 else 0
    except Exception:
        return 0

# ---- middleware that only acts when we have a final_response ----
@after_model
def token_cost_calculator(state: AgentState, runtime: Runtime) -> Dict[str, Any] | None:
    """
    Simple: only looks at state['messages'] (dataclass-like or dict-like entries).
    Accumulates token usage across AI messages and emits a single cost report
    when an AI message contains a 'final_response' in its content (JSON or substring).
    """
    if not isinstance(state, dict):
        return None

    messages = state.get("messages", [])
    if not messages:
        return None

    # accumulate totals across AI messages
    acc_input = 0
    acc_output = 0
    acc_total = 0
    any_known_part = False
    last_model_raw = None
    last_resp_meta: Dict[str, Any] = {}

    seen_final = False

    # iterate through the messages sequentially
    for idx, m in enumerate(messages):
        # determine message role/type (best-effort)
        msg_type = None
        if isinstance(m, dict):
            msg_type = m.get("type")
        else:
            msg_type = getattr(m, "type", None)

        is_structured_response = False
        if isinstance(m, dict):
            is_structured_response = "stuctured_response" in m
        else:
            is_structured_response = hasattr(m, "structured_response")

        if is_structured_response:
            print(f"\n=========token_cost_calculator: message #{idx} has structured_response.")

        # treat as AI message if type == 'ai' OR has response_metadata/usage_metadata keys
        is_ai = False
        if msg_type == "ai":
            is_ai = True
        elif is_structured_response:
            is_ai = True
        else:
            # fallback detection: presence of response_metadata or usage_metadata or tool_calls attribute typical of AI
            if (getattr(m, "response_metadata", None) or (isinstance(m, dict) and m.get("response_metadata"))) or \
               (getattr(m, "usage_metadata", None) or (isinstance(m, dict) and m.get("usage_metadata"))):
                is_ai = True

        if not is_ai:
            continue

        # parse usage from this AI message
        model_raw, in_t, out_t, tot_t, resp_meta = parse_message_usage(m)
        # accumulate only if tokens are present (>=0)
        if in_t is not None and in_t >= 0:
            acc_input += in_t
            any_known_part = True
        if out_t is not None and out_t >= 0:
            acc_output += out_t
            any_known_part = True
        if tot_t is not None and tot_t >= 0:
            acc_total += tot_t
        else:
            # if total missing but parts present, add their sum
            if in_t >= 0 and out_t >= 0:
                acc_total += (in_t + out_t)
        # remember last model/respmeta seen (use for pricing label & provider hint)
        if model_raw:
            last_model_raw = model_raw
            last_resp_meta = resp_meta or last_resp_meta

        # check for final_response marker in the message content
        # content may be a JSON string containing {"final_response": "..."}
        content_val = getattr(m, "content", None) if not isinstance(m, dict) else m.get("content")

        if "final_response" in str(content_val) or "Returning structured response" in str(content_val):
            seen_final = True

        if isinstance(content_val, str):
            # try JSON parse
            try:
                parsed = json.loads(content_val)
                if isinstance(parsed, dict) and "final_response" in parsed:
                    seen_final = True
                if "Returning structured response" in content_val:
                    seen_final = True
                    # continue scanning remaining messages (we still sum tokens from later AI messages that may exist)
            except Exception:
                # fallback: substring search (fast & robust)
                if '"final_response"' in content_val or "final_response" in content_val:
                    seen_final = True

    # if we didn't see a final response yet, do nothing (wait until final_response)
    if not seen_final:
        # debug
        logger.info("token_cost_calculator: final_response not seen yet - skipping cost calc.")
        return None

    # at this point we've accumulated token counts across AI messages up to current state
    # if acc_total is zero or zero-like, use conservative fallback over messages
    fallback_used = False
    if acc_total <= 0:
        fallback_used = True
        acc_total = fallback_token_estimate(messages)
        # if we used fallback, we don't have reliable splits; mark parts unknown
        if not any_known_part:
            # conservative split 40/60
            acc_input = int(math.floor(acc_total * 0.40))
            acc_output = acc_total - acc_input

    # choose canonical model label using the last AI message's metadata (common pattern)
    canonical = normalize_model_label(last_model_raw, last_resp_meta or {})
    pricing = PRICING_PER_1M.get(canonical)

    report = {
        "model_raw": last_model_raw,
        "model": canonical,
        "provider_hint": (last_resp_meta.get("model_provider") if isinstance(last_resp_meta, dict) else None),
        "usage": {
            "input_tokens": acc_input if acc_input >= 0 else -1,
            "output_tokens": acc_output if acc_output >= 0 else -1,
            "total_tokens": acc_total,
            "fallback_used": fallback_used,
        },
        "pricing_per_1M": pricing,
        "pricing_per_token": None,
        "cost_breakdown_usd": None,
    }

    if pricing is None:
        report["note"] = "No pricing configured for this model label. Update PRICING_PER_1M or extend normalize_model_label()."
        try:
            state["last_token_cost_report"] = report
        except Exception:
            pass
        logger.warning(f"Token cost skipped for model_raw='{last_model_raw}' canonical='{canonical}'; pricing not found.")
        return report

    # compute costs
    p_input_per = per_token(pricing["input"])
    p_output_per = per_token(pricing["output"])
    input_cost = acc_input * p_input_per
    output_cost = acc_output * p_output_per
    total_cost = input_cost + output_cost

    report["pricing_per_token"] = {"input": p_input_per, "output": p_output_per}
    report["cost_breakdown_usd"] = {"input_cost": input_cost, "output_cost": output_cost, "total_cost": total_cost}

    logger.info(f"[Token Cost] model={canonical} (raw={last_model_raw}) total_tokens={acc_total} cost=${total_cost:.6f}")
    try:
        state["last_token_cost_report"] = report
    except Exception:
        pass

    # return final report
    return report
