# Upstream issue draft: `inspect eval` loads a local `hf/` model twice

Status: draft, not posted. For the Inspect issue tracker (`UKGovernmentBEIS/inspect_ai`).
Found on inspect-ai 0.3.297 by the AIM Playground bug hunt (CPU run, SmolLM2-135M-Instruct).
AIM Playground's workaround is at the end.

## Title

`hf/` (and other local) models are loaded a second time by the model-info lookup for usage updates

## What happens

Any `inspect eval` of a task with a local Hugging Face model loads the weights twice in the one
process: once for the eval, and once more at the first model call that reports usage. The second
copy is kept (it goes into the `get_model()` cache), so the run holds two copies of the weights
for its whole length. A 7B model in bfloat16 needs about 30 GB instead of 15 GB; on a GPU where
one copy fits and two do not, the eval fails with an out-of-memory error at the first sample.
The second copy is also built without the eval's `-M` arguments (`device`, `dtype`, ...), so it
can land on another device, or in float32, than the one the user asked for.

The task needs nothing special. This one reproduces it:

```python
# t.py
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.solver import generate


@task
def tiny():
    return Task(dataset=[Sample(input="Say hi")], solver=generate())
```

```bash
pip install inspect-ai==0.3.297 torch transformers accelerate
inspect eval t.py --model hf/HuggingFaceTB/SmolLM2-135M-Instruct --max-tokens 5
```

Counting calls of `transformers.AutoModelForCausalLM.from_pretrained` (a wrapper installed from
`sitecustomize.py` that prints the stack) gives two calls. `Loading weights` progress bars also
appear twice with `--display plain`.

## Where it comes from

First load (expected):

```
inspect_ai/_eval/eval.py            eval_init
inspect_ai/model/_model.py          resolve_models -> resolve_model -> get_model
inspect_ai/model/_providers/hf.py   HuggingFaceAPI.__init__
```

Second load, on the first `ModelEvent` of the first sample:

```
inspect_ai/model/_model.py                 Model._generate ... complete
inspect_ai/log/_transcript.py              _event_updated -> _notify_subscribers
inspect_ai/agent/_acp/event_mapping.py     _map_model_event -> _build_usage_update   (line 881)
inspect_ai/model/_model_info.py            get_model_info -> _resolve_model_info     (line 395)
inspect_ai/model/_model.py                 get_model(model, api_key=MODEL_INFO_LOOKUP_API_KEY)
inspect_ai/model/_providers/hf.py          HuggingFaceAPI.__init__                   (loads the weights)
```

`_build_usage_update` wants the model's context window for the ACP usage update and calls the
public `get_model_info(event.model)`. For a name that is neither registered with
`set_model_info()` nor in the model database (true of nearly every `hf/` model),
`_resolve_model_info` falls back to "full provider instantiation" to get the canonical name:
`get_model(model, api_key=MODEL_INFO_LOOKUP_API_KEY)`. For an API provider that builds a client.
For `hf/` it loads the weights; for `vllm/` and `sglang/` it can start a server. The lookup then
finds nothing in the database anyway and returns `None`; the result is cached, so it happens once
per model name, and the model it built stays in the `get_model()` cache.

The same lookup loads a second copy under `inspect_ai.eval()` from Python.

## Expected

One load. A model-info lookup should not build a provider that loads weights or starts a server.

## Possible fixes

1. In `_build_usage_update`, use the lookup that does not build a provider
   (`_get_model_info_direct(event.model)`), as the provider code already does in several places.
   An unknown context window already means "skip the usage update".
2. Or, in `_resolve_model_info`, skip the provider fallback for providers that load weights or
   start servers (`hf`, `vllm`, `sglang`, `llama-cpp-python`, `transformer_lens`), or ask the
   provider class for the canonical name without building it.
3. Or pass the eval's own `Model` (which the event mapping could reach through the active model)
   instead of the name: `get_model_info(Model)` never builds anything.

Fix 1 is the smallest and removes the cost for every provider.

## Workaround today

Register empty info for the model before the first call; the lookup then answers from the
registry and builds nothing:

```python
from inspect_ai.model import ModelInfo, set_model_info

set_model_info("hf/HuggingFaceTB/SmolLM2-135M-Instruct", ModelInfo())
```

## What AIM Playground does

- `aim run` and `audit.run_all` register empty info for every local model they run
  (`audit._runs.register_local_model`) and build the model themselves, once per process
  (`resolve_model`).
- For tasks that Inspect runs itself (`inspect eval aim_playground/<name>`, the Colab notebook's
  style-leak cell, `inspect_ai.eval` from Python), the `local_model_info` hook
  (`audit._runs.LocalModelInfo`, loaded through the `inspect_ai` entry point) does the same when a
  task starts, for the task's model and its role models, keeping info that is already registered.
  It applies to every task in an environment where AIM Playground is installed, also tasks from
  other packages. Tests: CLI-112 (fast, a stand-in provider), CLI-116 (the real model).
- Limit: without AIM Playground installed, Inspect 0.3.297 still loads the model twice. The
  published 0.1.1 release does not have the hook; `examples/colab_t4.ipynb` pins that release, so
  its style-leak cell loads the model twice until the pin moves to a release with the hook.
- Remove the hook, `register_local_model` and the design/COMPAT.md exception (COMPAT-021) once the
  floor of supported Inspect versions has the fix.
