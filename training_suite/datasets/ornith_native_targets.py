"""Pack Ornith public responses and structured calls in the pinned native template."""

from __future__ import annotations


def tokenize_assistant_target(tokenizer, history, target, *, tools=None):
    """Return token ids and the first supervised token after the empty reasoning prefix."""
    if not history or history[-1]["role"] not in {"user", "tool"} or target["role"] != "assistant":
        raise ValueError("a supervised assistant turn must follow a user or tool message")
    if target.get("reasoning_content"):
        raise ValueError("only observable assistant output is supervised")
    template_options = {"tokenize": False, "enable_thinking": False}
    if tools is not None:
        template_options["tools"] = tools
    prefix = tokenizer.apply_chat_template(history, add_generation_prompt=True, **template_options)
    complete = tokenizer.apply_chat_template([*history, target], add_generation_prompt=False, **template_options)
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    complete_ids = tokenizer(complete, add_special_tokens=False)["input_ids"]
    if len(complete_ids) <= len(prefix_ids) or complete_ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError("native Ornith template changed the prompt at the assistant boundary")
    return complete_ids, len(prefix_ids)
