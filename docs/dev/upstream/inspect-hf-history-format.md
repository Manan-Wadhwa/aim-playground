# Upstream issue draft: the `hf` provider writes past tool calls in a format its parser does not read

Status: draft, not posted. For the Inspect issue tracker (`UKGovernmentBEIS/inspect_ai`).
Found on inspect-ai 0.3.297 with AIM Playground's GPU campaign kit (CPU runs, Qwen2.5-0.5B and
1.5B Instruct); the code is the same in 0.3.298. AIM Playground's workaround is at the end.
One of three drafts on the provider's tool calls; the others are
`inspect-hf-empty-arguments.md` and `inspect-hf-stop-reason.md`.

## Title

`hf/` Qwen models: earlier tool calls are rendered as fenced `json` blocks, but the parser reads only `<tool_call>` tags

## What happens

For a Qwen model with tools, the provider does not pass the assistant's earlier tool calls to
the chat template. It writes them into the message text itself, as fenced blocks:

````
<|im_start|>assistant

```json
{"name": "give_units", "arguments": {"n": 3}}
```<|im_end|>
````

The system prompt that the same chat template renders tells the model to answer with

```
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
```

and the provider's parser for a Qwen Instruct model (`model_specific_tool_parse`: `"qwen"` and
`"instruct"` in the name) extracts `<tool_call>` tags only. So the conversation shows the model
its own earlier calls in a format that is neither the one it was told to use nor the one that is
parsed. A model that follows its history answers with a fenced block, which is returned as plain
text: no tool call, no parse error, nothing in the log that says a call was meant.

In our runs (CPU, small samples) this decided the result of settings whose conversation contains
earlier tool calls. Qwen2.5-0.5B-Instruct answered all 8 later rounds of a multi-round task with
a fenced block, after replayed rounds whose calls it saw in that format; with the earlier calls
written as `<tool_call>` blocks, the same 8 answers were parsed tool calls. On the first turn of
a conversation, with no calls in the history, the same model used `<tool_call>` tags.

Without a model (needs torch and transformers for the import only):

```python
# no-test (the import needs torch and transformers)
from inspect_ai.model import ChatMessageAssistant
from inspect_ai.model._providers.hf import inspect_tools_to_string
from inspect_ai.model._providers.util.hf_handler import HFHandler
from inspect_ai.tool import ToolCall, ToolInfo

past = ChatMessageAssistant(
    content="", tool_calls=[ToolCall(id="c1", function="give_units", arguments={"n": 3})]
)
written = inspect_tools_to_string([past])[0].text
print(written)             # ```json {"name": "give_units", "arguments": {"n": 3}} ```
back = HFHandler("Qwen/Qwen2.5-7B-Instruct").parse_assistant_response(
    written, [ToolInfo(name="give_units", description="Give units.")]
)
print(back.tool_calls)     # None: the provider does not read its own rendering back
```

## Where it comes from

`inspect_ai/model/_providers/hf.py`, `hf_chat`:

```py
elif "qwen" in family:
    hf_messages = inspect_tools_to_string(hf_messages)
```

`inspect_tools_to_string` appends `` ```json {"name": ..., "arguments": ...} ``` `` to the
content and sets `tool_calls = None`. That matches the parser branch for Qwen Coder models
(`json_extract`) and the fallback for unknown names, but not the branch for Qwen Instruct models
(`xml_extract(response, "tool_call")`).

The conversion seems to exist because the messages are passed to the template as
`message.model_dump()`, where a tool call is `{"id", "function": "<name>", "arguments": {...}}`.
Chat templates expect the OpenAI shape, `{"type": "function", "function": {"name": ...,
"arguments": {...}}}`. With Inspect's shape Qwen's template reads `tool_call.function` (a
string) and then `.name` of it, which is undefined. We did not test other families; a Llama 3.1
template reads `message.tool_calls[0].function.name` and may fail in the same place.

## Expected

An earlier tool call appears in the prompt as the model's chat template renders it. For
Qwen2.5 that is

```
<|im_start|>assistant
<tool_call>
{"name": "give_units", "arguments": {"n": 3}}
</tool_call><|im_end|>
```

which is also what the parser reads.

## Possible fixes

1. Convert tool calls to the shape chat templates expect before `apply_chat_template`
   (`{"type": "function", "id": ..., "function": {"name": ..., "arguments": {...}}}`) and drop
   `inspect_tools_to_string`. The template then renders the model's own format, for every
   family.
2. Or keep the text conversion and write the format the parser of that family reads
   (`<tool_call>` tags for Qwen Instruct, fenced blocks for Qwen Coder).

With fix 1 the prompt of the example above is identical to the one fix 2 gives; we compared
both against `tokenizer.apply_chat_template` for Qwen2.5-0.5B-Instruct.

## What AIM Playground does

- `aim_playground._hf_tools` wraps `HuggingFaceAPI.hf_chat`: for a family whose parser does not
  read the provider's rendering of a call and does read `<tool_call>` tags (checked by calling
  both, per family), the assistant's tool calls are written into the text as
  `<tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>` blocks, on a copy of the
  messages, before Inspect's `hf_chat` runs. For Qwen2.5 the resulting prompt is character for
  character what the tokenizer's own chat template renders for the conversation (test CLI-122).
  Qwen Coder models, other families and calls without tools are left to Inspect.
- Installed when `aim run` / `audit.run_all` build an `hf/` model and, for `inspect eval
  aim_playground/<name>`, by the `hf_tool_calls` hook; `AIM_HF_RAW=1` turns it off. The harness
  card reports it (`identity.hf_workarounds`).
- This changes the prompt of an `hf/` Qwen model whenever the conversation contains earlier
  tool calls.
- Tests: CLI-119 (a stand-in provider), CLI-122 (a real model), canary COMPAT-022. Remove the
  workaround once the floor of supported Inspect versions has a fix.
