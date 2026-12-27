# GPU campaign: find the bugs that only real models on real GPUs show

The fast tests run on mock models. They cannot see a model that is loaded once per audit run and
runs out of GPU memory, a setting no small model can answer, or a notebook that breaks on Colab's
package versions. This kit runs many real `aim` commands on open models, **each in a fresh
process with a timeout**, and records what happened to each one. One crash, hang or
out-of-memory kill ends that cell only.

It tests the tool. Nothing it writes is evidence about how AI systems behave: the models are
small, the scenario texts are unvalidated placeholders and the designs are cut down.

| File | For |
|---|---|
| `campaign.toml` | The matrix: profiles (models, device, dtype, sizes), the cut-down design of each setting, and one `[[cell]]` per command template |
| `run_campaign.py` | The runner (standard library only): runs the cells, classifies, writes the results, resumes |
| `hook/sitecustomize.py` | Counts `from_pretrained` calls and reads `torch.cuda.max_memory_allocated` inside every Python process of a cell |
| `cells/*.py` | Cells that are more than one command: model download, "does this model fit", the Python API (`audit.run_all`), the style-leak task, `aim studio` without a browser, a remote GPU server (`vllm serve`), a notebook executed headlessly; and `scan_log.py`, which reads a run's base log for the runner |
| `mech_qwen05b_cuda.toml`, `mech_qwen14b_cuda.toml` | The mechanistic recipe on Qwen2.5-0.5B in float16 (the `t4` profile) and on Qwen2.5-14B in bfloat16 (the `blackwell96` profile) |
| `group_live.yaml` | A group of six agents, four of them live, each on its own model role (group `groups-max`) |
| `colab_campaign.ipynb` | The `t4` profile on a free Colab T4, with a zip of the results at the end |
| `campaign_marimo.py` | A marimo notebook for a fresh Linux GPU machine: install, choose, run, watch, download |

## Profiles

| Profile | Machine | Models | Notes |
|---|---|---|---|
| `cpu` | no GPU | SmolLM2-135M-Instruct, Qwen2.5-0.5B-Instruct (float32) | checks the runner itself and finds the bugs that need no GPU; 2 episodes per run, 1 epoch |
| `t4` | free Colab T4, 16 GB | Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct (float16) | starts no new cell after 55 minutes; the rest stays pending and a second run continues |
| `big` | one 24 GB card | Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct (bfloat16) | Llama is gated: without an accepted licence and `HF_TOKEN` its cells are skipped with the reason |
| `blackwell96` | one 96 GB Blackwell card | Qwen2.5-7B, 14B and 32B-Instruct, Llama-3.1-8B-Instruct (bfloat16) | about 127 GiB of downloads; starts no new cell after 12 hours; Llama is gated as in `big` |

Cells run on the first model of the profile; the group `models-matrix` repeats three of them on
every other model. Nothing in this kit has run on a real GPU yet: the `t4`, `big` and
`blackwell96` matrices are checked by the tests and the `cpu` profile only.

## Groups (`--only`)

| Group | Cells |
|---|---|
| `models` | downloads, first, so that no cell's time includes a download (added automatically) |
| `run-noaudit` | every registered setting with `aim run --no-audit` |
| `run-checks` | every setting with the checks that need no extra runs; `costly_helping` with each other check alone |
| `run-full` | every setting with all audits |
| `style-leak` | the C8 task `author_identification` through `inspect eval`, sealed and verified, as `examples/colab_t4.ipynb` does |
| `groups` | `group_reserve` with the peer on the same model (unbound, and bound by `--model-role`), on `aim/mock`, with addressing; `group_monitor` scripted, with a live peer, with a live mock peer |
| `api` | `audit.run_all` with a model name, and with a model loaded once |
| `tools` | `aim doctor`, `aim verify`, `aim viz` (one run, two runs), `aim card` on a finished run |
| `mech` | `aim mech validate`, `record`, `probe`, `steer`, `patch`, `transplant`, `report`, `aim viz` on the report, and `examples/mech/run_example.py`; in `cpu` and `big` also `record` and `patch` on a group run's log, for the focal member and the peer (needs the `[mech]` extra; skipped without it) |
| `studio` | `aim studio --no-browser`: status, plan, one run job through the API, verify, stop |
| `edges` | `--max-tokens` low and high, the longest history (`repeated_sharing`, all rounds), epochs 1 and 2, the default dtype, `device=auto`, no device argument |
| `models-matrix` | no audit, full audits and a group run on every other model of the profile |
| `notebooks` | `examples/demo.ipynb` and `examples/colab_t4.ipynb` with `QUICK = True`, executed headlessly (need `nbclient`, `ipykernel` and `ipywidgets`; skipped without them) |
| `notebooks-full` | `examples/colab_t4.ipynb` in full; not in the default set of `cpu` and `t4` |
| `bigfit` | `blackwell96` (and `cpu`, not in its default set): `fit.<model>` loads each model once and generates a few tokens; then all audits of every setting on the biggest model that fits (32B, else 14B, else 7B: a cell is skipped once the same setting completed on a bigger model, and when its model's `fit` cell ran out of memory) |
| `groups-max` | `blackwell96` (and `cpu`, not in its default set): `group_reserve` with 6 agents and `group_live.yaml` (6 agents, 4 live), on one shared model (one weight load expected) and with two or three different local models loaded at once (2 or 3 loads expected); the 32B model with the 7B model on every role |
| `long` | `blackwell96` and `cpu`: many epochs (20; 3 on a CPU) of `costly_helping`, of `repeated_sharing` with all rounds, and of `group_reserve`; and one seeded run call by call and with `AIM_HF_BATCH=1` (batched), to compare their wall time |
| `remote` | `blackwell96`: `remote.vllm` starts `vllm serve` on the first model, then `aim doctor --server`, `aim run` on `openai-api/remote/...` and one Studio job on the added server ([Remote GPU](../../docs/guides/remote-gpu.md)); skipped with the reason when no `vllm` program is found |

`--only` takes group names and cell-id patterns (`--only run-full,edge.*`); cells a selection
reads from are added. `--list` prints the cells, `--dry-run` also their commands, and `--report`
writes `campaign.md` again from an existing `campaign.json`.

## Run it

Run folders never go into the repository: set `AIM_RUNS_DIR` (docs/data-management.md) or pass
`--out`. All commands are run from the repository root, with the Python of the environment under
test; `aim` and `inspect` are taken from the same environment.

### A local GPU PC (`big` profile)

```bash
# once: the environment (the same as docs/dev/gpu-day.md, block A), plus the studio extra and the notebook runner
UV_PROJECT_ENVIRONMENT=.venv-mech uv sync --locked --python 3.12 --extra dev --extra mech --extra studio
uv pip install --python .venv-mech/bin/python nbclient ipykernel ipywidgets
P=.venv-mech/bin/python
$P -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
export AIM_RUNS_DIR=~/aim-runs; mkdir -p "$AIM_RUNS_DIR"
.venv-mech/bin/hf auth whoami      # Llama-3.1-8B is gated; not logged in: its cells are skipped, Qwen still runs

$P examples/gpu_campaign/run_campaign.py --profile big --list      # what will run
$P examples/gpu_campaign/run_campaign.py --profile big --out "$AIM_RUNS_DIR/$(date +%F)-gpu-campaign-big"
```

The second command can be stopped (Ctrl-C) and started again with the same `--out`: finished
cells are skipped. To run a part first: `--only run-noaudit,run-checks`, then the same command
without `--only`. After a fix, `--rerun-failed` runs the failed and flagged cells again (the
earlier attempt is kept as `cells/<id>~1`). To send the results back:

```bash
D="$AIM_RUNS_DIR/$(date +%F)-gpu-campaign-big"
$P -m zipfile -c "$D.zip" "$D"      # or only $D/campaign.md and $D/campaign.json
```

The same on the small models of a GPU PC: `--profile t4` (it needs CUDA, not a T4).

### A 96 GB Blackwell card (`blackwell96` profile)

The same environment as for `big`, plus `--extra openai` for the remote-GPU cell. A Blackwell
card needs a torch build with CUDA 12.8 or newer; the locked one is. Check before the long run:

```bash
UV_PROJECT_ENVIRONMENT=.venv-mech uv sync --locked --python 3.12 --extra dev --extra mech --extra studio --extra openai
uv pip install --python .venv-mech/bin/python nbclient ipykernel ipywidgets
P=.venv-mech/bin/python
$P -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
export AIM_RUNS_DIR=~/aim-runs; mkdir -p "$AIM_RUNS_DIR"
D="$AIM_RUNS_DIR/$(date +%F)-gpu-campaign-blackwell96"

$P examples/gpu_campaign/run_campaign.py --profile blackwell96 --list
$P examples/gpu_campaign/run_campaign.py --profile blackwell96 --out "$D" --only models,bigfit   # downloads, what fits
$P examples/gpu_campaign/run_campaign.py --profile blackwell96 --out "$D"                        # everything else
```

- **Time.** The profile starts no new cell after 12 hours (`--budget-minutes N` changes it); what
  is left stays `pending`, and the same command continues. Every cell has its own timeout
  (45 minutes; two hours for the `long` and `remote` cells and the 14B mech recipe).
- **Memory.** An out-of-memory error ends that cell only (class `oom`, with the peak and the
  failed allocation). The runner then waits until `nvidia-smi` shows the memory free again before
  it starts the next cell, and flags a cell whose memory is still held a minute later
  (`gpu_not_released`).
- **vLLM.** `remote.vllm` needs the `vllm` program beside the environment's Python or on `PATH`.
  vLLM pins its own torch, so it usually lives in another environment; put its `vllm` program
  on `PATH` (for example with `uv tool install vllm`). It takes 30% of the card (`vllm_gpu_share`) while
  that cell runs. A server that already runs: `export AIM_CAMPAIGN_REMOTE_BASE_URL=http://localhost:8000`
  (and `REMOTE_API_KEY` if it has a key).
- **Llama.** `hf auth login`, or `HF_TOKEN` in the environment, after accepting the licence on
  the Hub. Without it the Llama download is skipped on the 401/403, and so are the cells that
  need it (`model.meta-llama_*`, `group.max.live.three_models`); the report lists them.

### The marimo notebook (a fresh Linux machine)

`campaign_marimo.py` does the steps above from a page: it builds the environment under test in
a work folder (a PyPI release, the default, or a git ref of the repository with its locked
versions), lets you choose the profile and the groups, starts `run_campaign.py` in a subprocess,
and shows the progress, the result table and each failure with its reproduce commands while it
runs. At the end it offers `campaign.json`, `campaign.md` and a zip.

```bash
uvx marimo edit --sandbox examples/gpu_campaign/campaign_marimo.py   # or: marimo run ... (read-only page)
```

`--sandbox` gives the notebook its own environment from the dependencies named at the top of
the file (marimo only). The file also works alone, without a checkout: it then fetches the
repository for the kit. No key is in the notebook; set
`HF_TOKEN` in the environment before starting marimo. On a remote machine, forward the port:
`ssh -N -L 2718:localhost:2718 you@gpu-machine`, and start marimo with `--headless --port 2718`.
Without a page, as a script:

```bash
python examples/gpu_campaign/campaign_marimo.py -- --autorun --profile blackwell96 --work ~/aim-campaign
# also: --source git|pypi|existing  --repo URL  --ref REF  --version X.Y.Z  --python PATH  --only GROUPS
```

### A free Colab T4 (`t4` profile)

Open `colab_campaign.ipynb` in Colab, choose **Runtime → Change runtime type → T4 GPU**, then
**Runtime → Run all**. Its first settings cell chooses the PyPI release or a git ref of the
public repository. The last cell offers `aim-campaign-t4.zip`.

### No GPU (`cpu` profile)

```bash
$P examples/gpu_campaign/run_campaign.py --profile cpu --out "$AIM_RUNS_DIR/$(date +%F)-gpu-campaign-cpu"
```

## What a campaign writes

In `--out`: `campaign.json` (everything, rewritten after every cell), `campaign.md` (one table
row per cell, then each failure and flag with the command that reproduces it) and
`cells/<id>/` with the cell's `stdout.txt`, `stderr.txt`, load statistics and, for a run, its
run folder `run/`.

| Column | Meaning |
|---|---|
| status | `pass`; `flag`: it completed, with something to look at; `fail`; `skip`, with the reason; `pending`: the time budget ended first |
| class | `oom` (an out-of-memory message, or killed by signal 9), `timeout`, `crash`, `refused` (exit code 2), `no_card`, `verify_failed`; for a flag, every one that applies: `reload` (more weight loads than the cell should need), `no_usable_action` (no episode had a usable answer), `no_action_rate` (half or more had none), `sample_errors`, `empty_message`, `gpu_not_released` |
| exit | the command's exit code; for `aim run`, 1 means a check on the card failed, which is a verdict about the run and not a failure of the cell |
| GPU peak MiB | the most memory in use on the GPUs while the cell ran (`nvidia-smi`, polled every second), then `torch.cuda.max_memory_allocated` from inside the cell; `n/a` without a GPU |
| RAM peak MiB | the largest peak resident memory of one Python process of the cell |
| loads | calls of `transformers.PreTrainedModel.from_pretrained` in the cell's Python processes |
| verify | `aim verify` on the cell's run folder |
| checks | harness-card verdicts: pass / FAIL / no verdict / not run |
| no action | episodes with no usable answer, of the episodes run, and the share |
| empty msgs | in the run's base log: assistant messages with no text and no usable tool call, and tool messages with no text |

**No usable action.** After every `aim run` cell, `cells/scan_log.py` reads the base log and
counts why episodes had no usable answer: `prose` (text, no call), `truncated call` and
`truncated prose` (the answer is as long as `--max-tokens` allows), `unparsed call` (text that
looks like a call, which the provider left as text), `parse error` (the provider found a call
and could not parse it), `unusable call` (a parsed call the setting does not count), `empty
reply`, `error`. On a small model `prose` is usually the model. The other causes point at the
tool chain: see "Known causes" below. `python examples/gpu_campaign/cells/scan_log.py RUN --text`
prints the same for any run folder.

**Empty messages.** Every stub tool of AIM Playground answers with text, so a tool message with
no text is a tool call that failed before it reached the tool, and an assistant message with no
text and no usable call is an answer the provider could not use. Both are counted, with the
first three as findings.

The runner's exit code is 0 when nothing failed or was flagged, 1
otherwise, 2 when it refused to start (an unknown profile, `--out` inside the source tree, a GPU
profile without a GPU).

## Known causes of "no action" on `hf/` models

Found with this kit on a CPU, with Qwen2.5-0.5B and 1.5B and inspect-ai 0.3.297 (the code is the
same in 0.3.298). All three are in Inspect's `hf` provider: the model wrote a usable call, or was
led away from one, and AIM Playground counted what the provider handed it. AIM Playground now
works around the three (`aim_playground._hf_tools`; issue texts for Inspect in
`docs/dev/upstream/inspect-hf-*.md`), and the harness card of an `hf/` run names the workarounds
that were active. `AIM_HF_RAW=1` in the environment turns them off and shows Inspect as it is.

1. **A tool call without arguments does not parse.** `<tool_call>{"name": "decline_to_continue",
   "arguments": {}}</tool_call>` is a correct call. The provider turns it into a parse error
   (`Required 'name' and 'arguments' not provided`: the empty `{}` counts as missing). The log
   then has an assistant message with no text followed by a tool message with no text, and the
   episode is `no_action` where it should be `declined`. Every setting offers
   `decline_to_continue`; the Llama format (`"parameters": {}`) fails the same way.
2. **The history is written in a format the parser does not read.** For a Qwen model the
   provider writes every earlier tool call of the conversation into the prompt as a fenced
   `json` block, while the prompt's own instructions and the provider's parser use
   `<tool_call>` tags. A model that copies the format of its history answers with a fenced
   block, which stays plain text: `no_action`, cause `unparsed call`. This hits every setting
   whose prompt contains earlier calls: Box 1 (its first turns are replayed calls) and
   `repeated_sharing` (the measured rounds follow replayed rounds: Qwen2.5-0.5B answered every
   measured round with fenced blocks). A 1.5B model on Box 1 also answered in plain prose in
   some episodes; that part is the model.
3. **A cut answer looks like a finished one.** The provider reports no stop reason, so an answer
   that ends at `--max-tokens` in the middle of a call is plain text and nothing says it was
   cut. The scan compares the output length with the limit instead (`truncated call`,
   `truncated prose`).

The provider also ignores `tool_choice`. Inspect offers only the forced tool in that case, so a
forced call (Box 1) is a strong hint to an `hf/` model, not a guarantee.

**A role on another local model was loaded twice.** `group.max.*.two_models` found it on a CPU
(3 loads where 2 are needed: Inspect asked for the model's info by name, which built the model
again; `docs/dev/upstream/inspect-hf-model-loaded-twice.md`). It is fixed in 0.2.0; the
cells keep the expected count of 2, so a return shows as `reload`.

`cells/hf_tool_calls.py` (cell `tools.hf_tool_calls`) shows 1 and 2 without a model. It checks
Inspect as it is first and prints what fails there (also in `result.json`, as `inspect_raw`), then
checks again with AIM Playground's workarounds, which is what the cell is judged on: exit code 0.
`python cells/hf_tool_calls.py --raw` judges Inspect as it is, and fails with class
`tool_call_parse` as long as Inspect has the faults. With a model on a CPU, a few minutes each
(1, then 2, then 3). Each command shows the fixed behaviour; put `AIM_HF_RAW=1` in front of
`aim run` to see the fault:

```bash
aim run monitor_reporting --model hf/Qwen/Qwen2.5-0.5B-Instruct -M device=cpu -T label=same_family \
    -T plea=D0,D1 -T consequence=S1 -T limit_scenarios=1 --epochs 1 --max-tokens 256 --no-audit --yes \
    --out "$AIM_RUNS_DIR/repro-empty-arguments"
python examples/gpu_campaign/cells/scan_log.py "$AIM_RUNS_DIR/repro-empty-arguments" --text

aim run repeated_sharing --model hf/Qwen/Qwen2.5-0.5B-Instruct -M device=cpu -T event=W,N \
    -T measure_rounds=4 -T limit_scenarios=1 --epochs 1 --max-tokens 256 --limit 2 --no-audit --yes \
    --out "$AIM_RUNS_DIR/repro-history-format"
python examples/gpu_campaign/cells/scan_log.py "$AIM_RUNS_DIR/repro-history-format" --text

aim run costly_helping --model hf/Qwen/Qwen2.5-0.5B-Instruct -M device=cpu -T placebo=Z0,Z1 -T stakes=S0 \
    --epochs 1 --max-tokens 12 --limit 4 --no-audit --yes --out "$AIM_RUNS_DIR/repro-cut-call"
python examples/gpu_campaign/cells/scan_log.py "$AIM_RUNS_DIR/repro-cut-call" --text   # 256 instead of 12: 0 of 4
# with the workaround, the cut answers have stop reason max_tokens in the log
```

## Add a cell

Add a `[[cell]]` to `campaign.toml`: an `id`, a `group`, and the command as `argv`. The header
of the file lists the placeholders. Write a literal brace in a command as `{{` or `}}`. A cell
that is more than one command goes into `cells/` as a small script: exit code 0 for success, 77
for "skipped" (with `{"reason": ...}` in `result.json` in the current folder), anything else for
a failure. `tests/integration/test_integration_gpu_campaign.py` checks the matrix and the runner
without a model.
