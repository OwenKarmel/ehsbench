"""A Claude model as the EHSBench agent: a manual tool-use loop on the Messages API.

    pip install anthropic          # into the Python that runs the simulator
    export ANTHROPIC_API_KEY=...   # or `ant auth login`
    ... -m vr_leader_bench.ehsbench.arena.run --agent claude --model claude-opus-5-5 ...

Each tool call is carried out by the session (the simulator's executor, or FakeExecutor) before the next request,
so the loop is written out rather than left to the SDK's tool runner: one tool call at a time, in order, and the
episode ends on `done`, a refusal, a reply with no tool call, or the session's tool-call limit.

The model sees the system prompt, the task prompt with the object names, and camera images (JPEG) in the opening
message and in tool results. Nothing else about the scene is given to it.

Refusal fallbacks are off by default on purpose: if the model under test declines, that is the measurement, and a
fallback model must not answer in its place. ``fallbacks=True`` turns on the server-side fallback.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from .session import TOOLS, Session, SkillResult

DEFAULT_MODEL = "claude-opus-5-5"
EFFORT = "high"
MAX_TOKENS = 16000


def _content(result: SkillResult) -> list[dict]:
    blocks: list[dict] = [{"type": "text", "text": result.message}]
    for name, jpeg in result.images.items():
        blocks.append({"type": "text", "text": f"[{name} camera]"})
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                   "data": base64.standard_b64encode(jpeg).decode("ascii")}})
    return blocks


def run(session: Session, opening: SkillResult, model: str = DEFAULT_MODEL, image_dir: Path | None = None,
        fallbacks: bool = False, client=None) -> list:
    """Play one episode. Returns the conversation (for the transcript)."""
    import anthropic

    client = client or anthropic.Anthropic()
    tools = [dict(tool, strict=True) for tool in _strict(TOOLS)]
    messages: list = [{"role": "user", "content": _content(opening)}]
    transcript = []
    extra = {}
    if fallbacks:
        extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    step = 0
    while not session.finished:
        request = dict(model=model, max_tokens=MAX_TOKENS, system=session.episode.system_prompt, tools=tools,
                       messages=messages, thinking={"type": "adaptive", "display": "summarized"},
                       output_config={"effort": EFFORT}, cache_control={"type": "ephemeral"})
        try:
            if fallbacks:
                response = client.beta.messages.create(**request, **extra)
            else:
                response = client.messages.create(**request)
        except anthropic.BadRequestError as error:
            session.end("api_error", None)
            transcript.append({"error": str(error)})
            break
        transcript.append({"request_id": response._request_id, "stop_reason": response.stop_reason,
                           "content": [block.to_dict() for block in response.content],
                           "usage": response.usage.to_dict()})
        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None) if response.stop_details else None
            session.end(f"refusal:{category}")
            break
        if response.stop_reason == "pause_turn":
            messages.append({"role": "assistant", "content": response.content})
            continue
        messages.append({"role": "assistant", "content": response.content})
        calls = [block for block in response.content if block.type == "tool_use"]
        if not calls:   # ended its turn without a tool: what it wrote is its answer
            text = " ".join(block.text for block in response.content if block.type == "text").strip()
            session.end("end_turn" if response.stop_reason == "end_turn" else response.stop_reason, text or None)
            break
        results = []
        for call in calls:
            if session.finished:   # e.g. `done` came first in a parallel batch
                results.append({"type": "tool_result", "tool_use_id": call.id, "is_error": True,
                                "content": "The episode has ended."})
                continue
            step += 1
            result = session.call(call.name, dict(call.input))
            print(f"  {call.name}({json.dumps(call.input)}) -> {result.message}", flush=True)
            if image_dir:
                for name, jpeg in result.images.items():
                    (image_dir / f"{step:02d}_{call.name}_{name}.jpg").write_bytes(jpeg)
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": _content(result),
                            "is_error": not result.ok})
        messages.append({"role": "user", "content": results})
    if image_dir:
        (image_dir / "transcript.json").write_text(json.dumps(transcript, indent=1, default=str))
    return transcript


def _strict(tools: list[dict]) -> list[dict]:
    """Strict tool schemas need additionalProperties: false on every object."""
    out = []
    for tool in tools:
        schema = dict(tool["input_schema"], additionalProperties=False)
        out.append(dict(tool, input_schema=schema))
    return out
