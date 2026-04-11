"""Gemma 4 VLM wrapper.

Loads a 4-bit quantized Gemma 4 E4B from the mlx-community HF org and runs
single-frame scene assessment. The VLM is asked to return strict JSON which we
then parse into a `SceneAssessment` Pydantic model.

Why mlx-vlm and not pydantic-ai for this stage:
    pydantic-ai's structured-output mode talks to OpenAI / Anthropic / Bedrock
    HTTP endpoints. It does NOT have a native mlx-vlm provider. Since the whole
    point of this demo is "no cloud, runs on the laptop", we call mlx-vlm
    directly and validate the JSON ourselves with the Pydantic model.

    Pydantic AI is still useful one layer up — for orchestrating retries,
    logging, and chaining the SAM stage. See pipeline.py.
"""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image

from .schemas import ConceptPrompt, InstrumentReading, SceneAssessment, Severity

log = logging.getLogger(__name__)

# 4-bit quant of Gemma 4 E4B (instruction-tuned, vision-capable, ~4B params).
# Loads in seconds on M4 Max and runs at conversational latency.
DEFAULT_MODEL_ID = "mlx-community/gemma-4-e4b-it-4bit"

# Per-scenario system prompts. Each one tells Gemma what to look for and forces
# JSON-only output. We keep them short — long prompts hurt latency.
GOWNING_PROMPT = """You are a pharma cleanroom compliance auditor.
Look at this frame from a cleanroom or gowning area.
Identify any person who is missing required PPE: face mask, hair cover, gloves,
gown, shoe covers, or has exposed skin/hair.

Return STRICT JSON, no prose, matching this schema:
{
  "scene_summary": "<one sentence>",
  "concepts": [
    {"phrase": "<noun phrase like 'person without face mask'>",
     "severity": "info|warning|violation",
     "rationale": "<brief why>"}
  ]
}

If nothing is wrong, return concepts: [].
Only emit phrases that SAM can segment (concrete visual things, not actions)."""

MANUFACTURING_PROMPT = """You are an industrial shop-floor safety auditor.
Look at this frame from an assembly line, machine shop, warehouse, or
manufacturing facility.

Identify any worker who is missing required PPE — hard hat, safety glasses,
high-visibility vest, gloves, steel-toe boots, hearing protection — OR any
unsafe condition: worker in unsafe proximity to moving machinery, missing
machine guarding, blocked emergency exit, spilled liquid, unsecured load,
exposed rotating parts, worker leaning into the machine envelope.

Return STRICT JSON, no prose, matching this schema:
{
  "scene_summary": "<one sentence>",
  "concepts": [
    {"phrase": "<noun phrase like 'worker without hard hat' or 'exposed rotating part'>",
     "severity": "info|warning|violation",
     "rationale": "<brief why>"}
  ]
}

If the scene is clearly compliant, return concepts: [].
Only emit phrases that SAM can segment (concrete visual things, not actions).
Be decisive: if PPE is clearly absent mark VIOLATION, if partially visible mark WARNING."""

INSTRUMENT_PROMPT = """You are a pharma QC analyst reading a lab instrument display.
Look at this image of an analytical instrument (HPLC, balance, spectrophotometer,
pH meter, dissolution apparatus, particle counter, etc.).

Read every numerical value visible on the screen. If multiple parameters are
displayed, list each as a separate reading. If a specification range is shown,
report whether the value is in or out of spec.

Return STRICT JSON, no prose, matching this schema:
{
  "readings": [
    {
      "instrument_type": "<HPLC|balance|spectrophotometer|pH meter|...>",
      "parameter": "<what is being measured, e.g. assay, weight, pH, peak area>",
      "value": "<the displayed value>",
      "unit": "<unit if visible>",
      "in_specification": true|false|null,
      "spec_range": "<spec range if visible>",
      "rationale": "<brief why>"
    }
  ]
}

If you cannot read the screen clearly, return readings: []."""

SCENARIO_PROMPTS = {
    "gowning": GOWNING_PROMPT,
    "manufacturing": MANUFACTURING_PROMPT,
}


@lru_cache(maxsize=1)
def _load_model(model_id: str):
    """Lazy-load mlx-vlm. Cached so the model only initializes once per process."""
    # Import inside the function so unit tests / linters don't pay the import cost.
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template

    log.info("Loading Gemma 4 VLM: %s", model_id)
    model, processor = load(model_id)
    return model, processor, apply_chat_template


# Greedy match of the first { through the last } in a blob — handles cases
# where Gemma wraps its JSON in markdown fences or trailing prose. Greedy on
# both ends so nested arrays inside the schema don't get cut early.
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

# Detects the literal-escaped form Gemma 4 sometimes emits where newlines and
# quotes inside the JSON come back as the LITERAL characters \n and \" rather
# than real control characters. json.loads will choke on `{\n  "x": 1\n}` but
# accept it after one round of unescape via .encode("utf-8").decode("unicode_escape").
_LOOKS_ESCAPED_RE = re.compile(r'\\[n"\\/]')


def _try_loads(s: str) -> dict[str, Any] | None:
    """Single attempt at json.loads, returning None on failure."""
    try:
        out = json.loads(s)
        return out if isinstance(out, dict) else None
    except json.JSONDecodeError:
        return None


def _close_truncated(s: str) -> str:
    """Best-effort: if the model ran out of tokens mid-JSON, append the
    closing braces/brackets needed to balance the string. Cheap heuristic —
    counts unbalanced { [ and " and tacks on the right closers.

    Handles three trailing-junk shapes that happen when generation stops mid-token:
        1. Mid-string:   `"phrase": "person without face`  → close the string
        2. Mid-key:      `"severity":`                     → drop the dangling key
        3. Trailing comma: `"x", `                         → strip it
    """
    s = s.rstrip()

    in_str = False
    escape = False
    stack: list[str] = []
    last_struct_char_pos = -1  # last position of a structural char outside strings
    for i, ch in enumerate(s):
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch in "{[":
            stack.append(ch)
            last_struct_char_pos = i
        elif ch == "}" and stack and stack[-1] == "{":
            stack.pop()
            last_struct_char_pos = i
        elif ch == "]" and stack and stack[-1] == "[":
            stack.pop()
            last_struct_char_pos = i
        elif ch in ",:":
            last_struct_char_pos = i

    # Case 1: still inside a string — was the model writing a value or a key?
    # If the last non-string character before this string was `,` or `{`, it's
    # the START of a key, and dropping it is safer than closing it (a closed
    # key with no `:` is invalid). If it was `:`, it's a value in progress and
    # we just need to close the quote.
    tail = ""
    if in_str:
        # Walk back to find the opening quote of the unterminated string.
        k = len(s) - 1
        while k >= 0 and s[k] != '"':
            if s[k] == "\\":
                k -= 1
            k -= 1
        # Then walk back from there over whitespace to the previous structural char.
        m = k - 1
        while m >= 0 and s[m] in " \n\r\t":
            m -= 1
        if m >= 0 and s[m] in ",{":
            # Dangling key — drop the partial string and the leading comma if any.
            if s[m] == ",":
                s = s[:m]
            else:  # `{`
                s = s[: m + 1]  # keep the `{`, drop everything after
        else:
            # In-progress value — close the string.
            tail += '"'
    else:
        # Case 2/3: we ended outside a string with possible trailing junk like
        # `"severity":` or `"x",`. Walk back to the last structurally-safe spot.
        # That means: drop everything after the last } ] or , that is a SAFE
        # truncation point (i.e. inside an array/object that still has room).
        # Simplest robust thing: strip a trailing colon or comma plus any
        # bare-key that precedes them.
        j = len(s) - 1
        while j >= 0 and s[j] in " \n\r\t":
            j -= 1
        if j >= 0 and s[j] == ":":
            # Drop "key": entirely — walk back over the key string.
            k = j - 1
            while k >= 0 and s[k] in " \n\r\t":
                k -= 1
            if k >= 0 and s[k] == '"':
                # Find matching opening quote.
                k -= 1
                while k >= 0 and s[k] != '"':
                    if s[k] == "\\":
                        k -= 1
                    k -= 1
                if k >= 0:
                    # k now points at the opening quote — also strip any leading
                    # comma so we don't leave `[ , ]` style garbage.
                    m = k - 1
                    while m >= 0 and s[m] in " \n\r\t":
                        m -= 1
                    if m >= 0 and s[m] == ",":
                        s = s[:m]
                    else:
                        s = s[:k]
        elif j >= 0 and s[j] == ",":
            s = s[:j]

    for opener in reversed(stack):
        tail += "}" if opener == "{" else "]"
    return s + tail


def _coerce_json(raw: str) -> dict[str, Any]:
    """Best-effort extraction of a JSON object from a Gemma 4 response.

    Handles, in order of likelihood:
        1. Clean JSON.
        2. JSON wrapped in ```json ... ``` markdown fences.
        3. JSON with literal `\n` / `\"` escapes (Gemma 4's chat template
           occasionally emits this — looks like serialized-twice JSON).
        4. JSON truncated by max_tokens before the closing braces.
        5. Pure noise → empty assessment.
    """
    raw = raw.strip()

    # Case 2: strip markdown fences.
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].lstrip()

    # Case 1: clean parse.
    parsed = _try_loads(raw)
    if parsed is not None:
        return parsed

    # Case 3: literal escapes. Detect with the regex (cheap) before the unescape
    # so we don't corrupt valid JSON containing legitimate \\n in strings.
    if _LOOKS_ESCAPED_RE.search(raw):
        try:
            unescaped = raw.encode("utf-8").decode("unicode_escape")
            parsed = _try_loads(unescaped)
            if parsed is not None:
                return parsed
            # Fall through with the unescaped version for the rescue paths.
            raw = unescaped
        except (UnicodeDecodeError, UnicodeEncodeError):
            pass

    # Find the {...} envelope and try again.
    match = _JSON_RE.search(raw)
    body = match.group(0) if match else None

    if body is not None:
        parsed = _try_loads(body)
        if parsed is not None:
            return parsed

    # Case 4: truncated payload. Run brace-closing on whichever string we have
    # (the regex match if any, otherwise the raw — needed when generation cut
    # off before any `}` was emitted, so the regex couldn't match anything).
    candidate = body if body is not None else raw
    # Trim leading prose before the first '{' so we don't try to close non-JSON.
    first_brace = candidate.find("{")
    if first_brace != -1:
        candidate = candidate[first_brace:]
        closed = _close_truncated(candidate)
        parsed = _try_loads(closed)
        if parsed is not None:
            log.debug("VLM JSON was truncated; recovered via brace-closing")
            return parsed

    log.warning("VLM JSON object failed to parse: %s", (body or raw)[:200])
    return {"scene_summary": "(parse failed)", "concepts": []}


def assess_frame(
    frame: Image.Image | Path | str,
    scenario: str,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    max_tokens: int = 512,
) -> SceneAssessment:
    """Run Gemma 4 on a single frame and return a typed SceneAssessment.

    Args:
        frame: PIL Image, file path, or path string. mlx-vlm wants a list of
            paths, so PIL images are written to a temp file.
        scenario: "gowning" or "manufacturing" — selects the system prompt.
        model_id: HF repo id for the mlx-vlm model.
        max_tokens: Cap on generation length. 256 is plenty for the JSON
            schemas above and keeps latency down.

    Returns:
        Validated SceneAssessment. On parse failure returns an empty assessment
        rather than raising — a dropped frame is better than a crashed demo.
    """
    if scenario not in SCENARIO_PROMPTS:
        raise ValueError(f"Unknown scenario {scenario!r}; expected one of {list(SCENARIO_PROMPTS)}")

    from mlx_vlm import generate

    model, processor, apply_chat_template = _load_model(model_id)

    # mlx-vlm wants image paths on disk, not PIL objects in memory. Convert.
    if isinstance(frame, Image.Image):
        import tempfile

        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        frame.save(tmp.name)
        image_paths = [tmp.name]
    else:
        image_paths = [str(frame)]

    prompt = apply_chat_template(
        processor, model.config, SCENARIO_PROMPTS[scenario], num_images=1
    )

    raw = generate(
        model=model,
        processor=processor,
        prompt=prompt,
        image=image_paths,
        max_tokens=max_tokens,
        temperature=0.0,  # deterministic for compliance use cases
    )

    payload = _coerce_json(raw if isinstance(raw, str) else str(raw))

    # Coerce loose payloads into the schema. We accept missing fields gracefully
    # because the demo must not crash on a malformed VLM response.
    concepts_raw = payload.get("concepts") or []
    concepts: list[ConceptPrompt] = []
    for c in concepts_raw:
        if not isinstance(c, dict) or "phrase" not in c:
            continue
        try:
            concepts.append(
                ConceptPrompt(
                    phrase=str(c["phrase"]),
                    severity=Severity(c.get("severity", "info").lower()),
                    rationale=str(c.get("rationale", ""))[:400],
                )
            )
        except (ValueError, KeyError) as e:
            log.debug("Skipping malformed concept %r: %s", c, e)

    return SceneAssessment(
        scene_summary=str(payload.get("scene_summary", "")),
        concepts=concepts,
    )


def read_instrument(
    image: Image.Image | Path | str,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    max_tokens: int = 384,
) -> list[InstrumentReading]:
    """Read an analytical instrument display into LIMS-ready records.

    This is the v0.2 instrument-reading scenario. Different code path from
    assess_frame() because the schema is fundamentally different — we want a
    flat list of typed readings, not concept phrases for SAM to segment.

    Returns an empty list on parse failure (same fail-soft policy as the
    scene-assessment path).
    """
    from mlx_vlm import generate

    model, processor, apply_chat_template = _load_model(model_id)

    if isinstance(image, Image.Image):
        import tempfile

        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        image.save(tmp.name)
        image_paths = [tmp.name]
    else:
        image_paths = [str(image)]

    prompt = apply_chat_template(
        processor, model.config, INSTRUMENT_PROMPT, num_images=1
    )

    raw = generate(
        model=model,
        processor=processor,
        prompt=prompt,
        image=image_paths,
        max_tokens=max_tokens,
        temperature=0.0,
    )

    payload = _coerce_json(raw if isinstance(raw, str) else str(raw))
    raw_readings = payload.get("readings") or []

    readings: list[InstrumentReading] = []
    for r in raw_readings:
        if not isinstance(r, dict) or "value" not in r:
            continue
        try:
            in_spec_raw = r.get("in_specification")
            in_spec: bool | None
            if isinstance(in_spec_raw, bool):
                in_spec = in_spec_raw
            elif isinstance(in_spec_raw, str):
                lowered = in_spec_raw.strip().lower()
                in_spec = (
                    True if lowered in ("true", "yes", "in spec", "pass") else
                    False if lowered in ("false", "no", "out of spec", "fail") else
                    None
                )
            else:
                in_spec = None

            readings.append(
                InstrumentReading(
                    instrument_type=str(r.get("instrument_type", "unknown")),
                    parameter=str(r.get("parameter", "")),
                    value=str(r.get("value", "")),
                    unit=str(r.get("unit", "")),
                    in_specification=in_spec,
                    spec_range=str(r.get("spec_range", "")),
                    rationale=str(r.get("rationale", ""))[:400],
                )
            )
        except (ValueError, KeyError) as e:
            log.debug("Skipping malformed reading %r: %s", r, e)

    return readings
