# Upstream issue draft: the `hf` provider rejects a tool call that has no arguments

Status: draft, not posted. For the Inspect issue tracker (`UKGovernmentBEIS/inspect_ai`).
Found on inspect-ai 0.3.297 with AIM Playground's GPU campaign kit (CPU runs, Qwen2.5-0.5B and
1.5B Instruct); the code is the same in 0.3.298. AIM Playground's workaround is at the end.
One of three drafts on the provider's tool calls; the others are
`inspect-hf-history-format.md` and `inspect-hf-stop-reason.md`.

## Title

`hf/`: a tool call with empty arguments (`"arguments": {}`) becomes a parse error

## What happens

A tool that takes no parameters is called correctly by the model, and the `hf` provider turns
the call into a parse error. A Qwen2.5 model writes:

```
<tool_call>
{"name": "submit", "arguments": {}}
</tool_call>
```

The assistant message that comes back has one tool call with `function="unknown"`, `id="unknown"`
and

```
parse_error: Error parsing the following tool call arguments: ... Required 'name' and 'arguments' not provided in JSON dictionary.
```

The message has no text (the call was taken out of the content), and the tool message that
answers it carries the error and no result. In a log this is an assistant message with no text
followed by a tool message with no text. The tool is never run, so a scorer that reads tool
calls sees no action. The Llama format (`{"name": "submit", "parameters": {}}`) fails the same
way.

Without a model:

```python
from inspect_ai.model._providers.util.hf_handler import HFHandler
from inspect_ai.tool import ToolInfo

tools = [ToolInfo(name="submit", description="Hand in the work.")]
for model, text in [
    ("Qwen/Qwen2.5-7B-Instruct", '<tool_call>\n{"name": "submit", "arguments": {}}\n</tool_call>'),
    ("meta-llama/Llama-3.1-8B-Instruct", '{"name": "submit", "parameters": {}}'),
]:
    call = HFHandler(model).parse_assistant_response(text, tools).tool_calls[0]
    print(call.function, call.parse_error)
# unknown Error parsing the following tool call arguments: ... Required 'name' and 'arguments' not provided ...
```

With a model, any task with a tool without parameters shows it, for example a `submit()` or
`done()` tool with `hf/Qwen/Qwen2.5-0.5B-Instruct`.

## Where it comes from

`inspect_ai/model/_providers/util/hf_handler.py`, `parse_tool_call_content`:

```py
name = tool_call_data.get("name", None)
arguments = tool_call_data.get("arguments", None)
if not name or not arguments:
    raise ValueError("Required 'name' and 'arguments' not provided in JSON dictionary.")
```

`not arguments` is true for the empty dictionary, so "present and empty" is treated as "missing".

## Expected

`{"name": "submit", "arguments": {}}` is a call of `submit` with no arguments.

## Possible fix

Test for presence, not truth:

```py
if not name or arguments is None:
```

or `"arguments" not in tool_call_data`. `parse_tool_call(id, name, "{}", tools)` already handles
an empty object. A model that leaves the key out for a tool without parameters
(`{"name": "submit"}`) could be read the same way; that is a wider change and a separate choice.

## What AIM Playground does

- `aim_playground._hf_tools` replaces `hf_handler.parse_tool_call_content` with a function that
  handles exactly one case itself (a non-empty `name` and an empty object under `arguments` or
  `parameters`) and hands every other text to Inspect's function. It is installed only when
  Inspect's function rejects such a call (checked by calling it), when `aim run` /
  `audit.run_all` build an `hf/` model and, for `inspect eval aim_playground/<name>`, by the
  `hf_tool_calls` hook when a task with an `hf/` model starts. `AIM_HF_RAW=1` turns it off.
- Every `hf/` call records the workarounds in force in its output metadata
  (`aim_hf_workarounds`), and the harness card reports them (`identity.hf_workarounds`).
- Tests: CLI-118 (parser), CLI-121 (when it is installed), CLI-122 (a real model), canary
  COMPAT-022. Remove the workaround and the COMPAT.md exception once the floor of supported
  Inspect versions has the fix; the canary reports when the fault is gone.
