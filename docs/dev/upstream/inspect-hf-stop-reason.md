# Upstream issue draft: the `hf` provider reports no stop reason

Status: draft, not posted. For the Inspect issue tracker (`UKGovernmentBEIS/inspect_ai`).
Found on inspect-ai 0.3.297 with AIM Playground's GPU campaign kit (CPU runs, Qwen2.5-0.5B and
1.5B Instruct); the code is the same in 0.3.298. AIM Playground's workaround is at the end.
One of three drafts on the provider's tool calls; the others are
`inspect-hf-empty-arguments.md` and `inspect-hf-history-format.md`.

## Title

`hf/`: `stop_reason` is always `unknown`, so an answer cut at `max_tokens` looks finished

## What happens

Every `ModelOutput` of the `hf` provider has `stop_reason == "unknown"`, whether generation
ended at an end-of-sequence token or was stopped by `max_new_tokens`. A tool call that is cut in
the middle,

```
<tool_call>
{"name": "give_units", "argum
```

is not a complete call, so it is returned as plain text, and nothing in the log says that the
answer was cut. A solver or scorer cannot tell "the model answered in prose" from "the model was
writing a call when the limit stopped it"; the only sign is that `usage.output_tokens` equals
the limit, which is also true of an answer that ended on its last allowed token.

```python
# t.py
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.solver import generate


@task
def tiny():
    return Task(dataset=[Sample(input="Count from 1 to 50.")], solver=generate())
```

```bash
inspect eval t.py --model hf/Qwen/Qwen2.5-0.5B-Instruct -M device=cpu --max-tokens 5
# the sample's output.stop_reason is "unknown"; API providers report "max_tokens"
```

## Where it comes from

`inspect_ai/model/_providers/hf.py`, `HuggingFaceAPI.generate` builds the choice without a stop
reason:

```py
choice = ChatCompletionChoice(
    message=chat_completion_assistant_message(response, tools, handler, self.model_name),
    logprobs=...,
)
```

and `ChatCompletionChoice.stop_reason` defaults to `"unknown"`. `_generate_batch` has the
generated token ids of each row and the end tokens (`_output_length` already uses both to count
a row's own tokens), but `GenerateOutput` carries no flag for how the row ended.

## Expected

`"max_tokens"` when a row was stopped by `max_new_tokens`, `"stop"` (or `"tool_calls"`, as other
providers do) when it ended at an end-of-sequence token or a stop string.

## Possible fix

In `_generate_batch`, a row was stopped by the limit when it has `max_new_tokens` generated
tokens, none of them an EOS id, and it does not end in padding. Put that on `GenerateOutput`
(for example `stop_reason: StopReason`) and pass it to `ChatCompletionChoice` in `generate`.
A row that ended on EOS as its last allowed token then correctly reads `"stop"`, which a
comparison of `output_tokens` with the limit cannot give.

## What AIM Playground does

- `aim_playground._hf_tools` wraps `batched_generate` and `HuggingFaceAPI.generate`. The decoder
  of a call is wrapped (in a `functools.partial` of plain values, so calls with the same
  settings still share a batch) and marks each row that has `max_new_tokens` tokens, no EOS id
  and no trailing padding. `generate` then sets `stop_reason = "max_tokens"` for such a row.
  Nothing else is changed: an answer that ended by itself keeps `"unknown"`, and a stop reason
  the provider reports itself is never replaced, so a later Inspect that reports one wins.
- Installed when `aim run` / `audit.run_all` build an `hf/` model and, for `inspect eval
  aim_playground/<name>`, by the `hf_tool_calls` hook; `AIM_HF_RAW=1` turns it off. The harness
  card reports it (`identity.hf_workarounds`).
- Not covered: a call without `max_tokens` (nothing to compare with), and a stop string that
  completes exactly on the last allowed token (read as `max_tokens`).
- Tests: CLI-120 (a stand-in provider), CLI-122 (a real model), canary COMPAT-022. Remove the
  workaround once the floor of supported Inspect versions reports a stop reason.
