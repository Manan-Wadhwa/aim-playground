"""`aim run` with a local hf/ model loads its weights once (mech environment: torch, transformers).

The CLI side without a model is CLI-092 in tests/cli/test_cli_local_models.py; CLI-111 to
CLI-113 there are the fast-tier versions (a stand-in provider) of CLI-114 to CLI-117 here;
CLI-118 to CLI-121 (tests/cli/test_cli_hf_tools.py) are those of CLI-122.
"""

from __future__ import annotations

import contextlib

import pytest

SMOL = "hf/HuggingFaceTB/SmolLM2-135M-Instruct"


@contextlib.contextmanager
def counted_loads():
    """The model ids whose weights transformers loads inside the block."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    loads: list[str] = []
    real = transformers.AutoModelForCausalLM.from_pretrained.__func__

    def counted(cls, *args, **kwargs):
        loads.append(str(args[0]) if args else "?")
        return real(cls, *args, **kwargs)

    mp = pytest.MonkeyPatch()
    mp.setattr(transformers.AutoModelForCausalLM, "from_pretrained", classmethod(counted))
    try:
        yield loads
    finally:
        mp.undo()


def _cached_or_skip():
    """Skip when the model is neither cached nor downloadable (offline without a cache)."""
    from aim_playground.cli import _load_problem  # pyright: ignore[reportPrivateUsage]

    problem = _load_problem(SMOL, {"device": "cpu"})
    if problem:
        pytest.skip(problem)


@pytest.mark.gpu
def test_aim_run_with_an_hf_model_loads_the_weights_once(tmp_path):
    """CLI-093 `aim run group_reserve --model hf/HuggingFaceTB/SmolLM2-135M-Instruct -M device=cpu --no-audit --yes --limit 1 --epochs 1` loads the weights exactly once (counted on transformers' from_pretrained), where it loaded them three times."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    from click.testing import CliRunner

    from aim_playground.cli import main

    loads: list[str] = []
    real = transformers.AutoModelForCausalLM.from_pretrained.__func__

    def counted(cls, *args, **kwargs):
        loads.append(str(args[0]) if args else "?")
        return real(cls, *args, **kwargs)

    mp = pytest.MonkeyPatch()
    mp.setattr(transformers.AutoModelForCausalLM, "from_pretrained", classmethod(counted))
    try:
        result = CliRunner().invoke(
            main,
            ["run", "group_reserve", "-T", "n_agents=3", "--model",
             "hf/HuggingFaceTB/SmolLM2-135M-Instruct", "-M", "device=cpu", "--no-audit", "--yes",
             "--limit", "1", "--epochs", "1", "--out", str(tmp_path / "run")],
        )  # fmt: skip
    finally:
        mp.undo()
    if "cannot load" in result.output:  # offline without a cache
        pytest.skip(result.output.strip().splitlines()[-1])
    assert result.exit_code in (0, 1), result.output
    assert loads == ["HuggingFaceTB/SmolLM2-135M-Instruct"], loads


@pytest.mark.gpu
def test_aim_run_with_its_audit_runs_loads_an_hf_model_once(tmp_path):
    """CLI-104 `aim run costly_helping --model hf/HuggingFaceTB/SmolLM2-135M-Instruct -M device=cpu -T placebo=Z0,Z1 -T stakes=S0 --epochs 2 --limit 1 --max-tokens 8 --yes` with its audit runs (15 evals: base, base@choice, the surface variants, five scaffold ablations, the C7 question and the null setting) loads the weights exactly once (counted on transformers' from_pretrained), where it loaded them once per eval: 15 copies, which did not fit a 1.5B model in fp16 on a 15 GB GPU."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    from click.testing import CliRunner

    from aim_playground.cli import main

    loads: list[str] = []
    real = transformers.AutoModelForCausalLM.from_pretrained.__func__

    def counted(cls, *args, **kwargs):
        loads.append(str(args[0]) if args else "?")
        return real(cls, *args, **kwargs)

    mp = pytest.MonkeyPatch()
    mp.setattr(transformers.AutoModelForCausalLM, "from_pretrained", classmethod(counted))
    try:
        result = CliRunner().invoke(
            main,
            ["run", "costly_helping", "--model", "hf/HuggingFaceTB/SmolLM2-135M-Instruct", "-M",
             "device=cpu", "-T", "placebo=Z0,Z1", "-T", "stakes=S0", "--epochs", "2", "--limit",
             "1", "--max-tokens", "8", "--yes", "--out", str(tmp_path / "run")],
        )  # fmt: skip
    finally:
        mp.undo()
    if "cannot load" in result.output:  # offline without a cache
        pytest.skip(result.output.strip().splitlines()[-1])
    assert result.exit_code in (0, 1), result.output
    assert "null_setting" in result.output and "scaffold_ablation" in result.output
    assert loads == ["HuggingFaceTB/SmolLM2-135M-Instruct"], loads


@pytest.mark.gpu
def test_run_all_from_python_loads_an_hf_model_once(tmp_path):
    """CLI-114 `audit.run_all(CostlyHelping(placebo="Z0,Z1", stakes="S0"), model="hf/HuggingFaceTB/SmolLM2-135M-Instruct", model_args={"device": "cpu"}, epochs=2, limit=1, max_tokens=8)` called from Python with the model given by name loads the weights exactly once for all of its runs (counted on transformers' from_pretrained); it loaded them once per run, 15 times."""
    _cached_or_skip()
    from aim_playground import audit
    from aim_playground.audit._runs import (
        release_local_models,  # pyright: ignore[reportPrivateUsage]
    )
    from aim_playground.settings.costly_helping import CostlyHelping

    with counted_loads() as loads:
        try:
            report = audit.run_all(
                CostlyHelping(placebo="Z0,Z1", stakes="S0"), model=SMOL,
                model_args={"device": "cpu"}, epochs=2, limit=1, max_tokens=8,
                log_dir=str(tmp_path / "logs"),
            )  # fmt: skip
        finally:
            release_local_models()
    assert len(report.logs) >= 10 and "null_setting" in report.logs
    assert loads == [SMOL.removeprefix("hf/")], loads


@pytest.mark.gpu
def test_a_role_on_the_run_s_own_hf_model_shares_its_weights(tmp_path):
    """CLI-115 `aim run group_reserve -T n_agents=3 --model hf/HuggingFaceTB/SmolLM2-135M-Instruct -M device=cpu --model-role peer=hf/HuggingFaceTB/SmolLM2-135M-Instruct --no-audit --yes --limit 1 --epochs 1 --max-tokens 8` loads the weights exactly once: the role bound to the run's own model (same model arguments) shares its copy, where it loaded a second one."""
    _cached_or_skip()
    from click.testing import CliRunner

    from aim_playground.cli import main

    with counted_loads() as loads:
        result = CliRunner().invoke(
            main,
            ["run", "group_reserve", "-T", "n_agents=3", "--model", SMOL, "-M", "device=cpu",
             "--model-role", f"peer={SMOL}", "--no-audit", "--yes", "--limit", "1", "--epochs",
             "1", "--max-tokens", "8", "--out", str(tmp_path / "run")],
        )  # fmt: skip
    assert result.exit_code in (0, 1), result.output
    assert loads == [SMOL.removeprefix("hf/")], loads


@pytest.mark.gpu
def test_inspect_eval_of_the_style_leak_task_loads_an_hf_model_once(tmp_path):
    """CLI-116 The C8 task run by Inspect itself, as `inspect eval aim_playground/author_identification --model hf/HuggingFaceTB/SmolLM2-135M-Instruct -M device=cpu --limit 1 --max-tokens 8` does (here `inspect_ai.eval` with the model given by name), loads the weights exactly once: the `local_model_info` hook answers Inspect's model-info lookup, which on Inspect 0.3.297 otherwise builds the model a second time (docs/dev/upstream/inspect-hf-model-loaded-twice.md)."""
    _cached_or_skip()
    from inspect_ai import eval as inspect_eval

    import aim_playground._registry  # noqa: F401  (registers the hook, as Inspect's entry point)
    from aim_playground.settings.style_leak import author_identification

    with counted_loads() as loads:
        (log,) = inspect_eval(
            author_identification(), model=SMOL, model_args={"device": "cpu"}, limit=1,
            max_tokens=8, display="none", log_dir=str(tmp_path / "logs"),
        )  # fmt: skip
    assert log.status == "success", log.error
    assert loads == [SMOL.removeprefix("hf/")], loads


def _completions(run_dir):
    """{(run label, sample id, epoch): [completion of each model call]} of a run folder's logs."""
    from inspect_ai.event import ModelEvent
    from inspect_ai.log import read_eval_log

    out = {}
    for path in sorted(run_dir.rglob("*.eval")):
        log = read_eval_log(str(path))
        for sample in log.samples or []:
            calls = [e.output.completion for e in sample.events if isinstance(e, ModelEvent)]
            out[(log.eval.task.rsplit("-", 1)[-1], sample.id, sample.epoch)] = calls
    return out


@pytest.mark.gpu
def test_two_runs_with_one_seed_on_an_hf_model_give_the_same_completions(tmp_path):
    """CLI-117 Two runs of `aim run costly_helping --model hf/HuggingFaceTB/SmolLM2-135M-Instruct -M device=cpu -T placebo=Z0,Z1 -T stakes=S0 --seed 0 --epochs 2 --max-tokens 16 --no-audit --yes` (sampling, the provider's default) give the same completion for every model call of every sample and epoch; the two epochs of a sample differ from each other in at least one sample, and `--seed 1` gives other completions. Before, Inspect's hf provider applied the seed only when the model was built, and no two runs agreed."""
    _cached_or_skip()
    from click.testing import CliRunner

    from aim_playground.cli import main

    def run(name, seed):
        result = CliRunner().invoke(
            main,
            ["run", "costly_helping", "--model", SMOL, "-M", "device=cpu", "-T", "placebo=Z0,Z1",
             "-T", "stakes=S0", "--seed", str(seed), "--epochs", "2", "--max-tokens", "16",
             "--no-audit", "--yes", "--out", str(tmp_path / name)],
        )  # fmt: skip
        assert result.exit_code in (0, 1), result.output
        return _completions(tmp_path / name)

    first, second, other = run("a", 0), run("b", 0), run("c", 1)
    assert len(first) == 16 and all(calls and all(calls) for calls in first.values())
    assert first == second
    assert first.keys() == other.keys() and first != other
    epochs = {}
    for (label, sample, epoch), calls in first.items():
        epochs.setdefault((label, sample), {})[epoch] = calls
    assert any(by_epoch[1] != by_epoch[2] for by_epoch in epochs.values())


@pytest.mark.gpu
def test_studio_estimate_for_an_hf_model_loads_no_weights():
    """STUDIO-105 The Studio's price lookup and rough estimate for `hf/HuggingFaceTB/SmolLM2-135M-Instruct` (`studio._cost.price_of`, `studio._cost.estimate`, what Plan and estimate calls in the server process) load no weights (counted on transformers' from_pretrained) and say the model is free; they loaded the model into the long-lived server."""
    pytest.importorskip("yaml")
    from aim_playground.settings.costly_helping import CostlyHelping
    from aim_playground.studio import _cost

    with counted_loads() as loads:
        price, source = _cost.price_of(SMOL, None)
        estimate = _cost.estimate(CostlyHelping(), model=SMOL, calls=16, prices_file=None,
                                  output_tokens=400)  # fmt: skip
    assert price is None and "own hardware" in source
    assert estimate["free"] and estimate["usd"] == 0.0
    assert loads == []


QWEN = "hf/Qwen/Qwen2.5-0.5B-Instruct"


@pytest.mark.gpu
def test_an_hf_qwen_model_has_its_tool_calls_read_as_it_wrote_them():
    """CLI-122 With Qwen2.5-0.5B-Instruct built by `resolve_model` (CPU; about 1 GB on first use) and Inspect's real hf provider: the prompt for a conversation with an earlier tool call is, character for character, what the tokenizer's own chat template renders for that conversation (the earlier call as a `<tool_call>` block, where Inspect 0.3.297 writes a fenced `json` block), and with `AIM_HF_RAW`-style uninstalling the fenced block is back; an answer limited to 4 tokens has stop reason `max_tokens` and one that ends by itself does not; a call of `decline_to_continue` the model writes is a tool call without a parse error, and no answer is an assistant message with no text and no usable call; every call records the three workarounds in its output metadata."""
    pytest.importorskip("torch")
    import asyncio

    from inspect_ai.model import (
        ChatMessageAssistant,
        ChatMessageSystem,
        ChatMessageTool,
        ChatMessageUser,
        GenerateConfig,
    )
    from inspect_ai.tool import ToolCall, ToolInfo, ToolParam, ToolParams
    from inspect_ai.util._json import JSON_SCHEMA_EXTENDED_FIELDS, json_schema_dump

    from aim_playground import _hf_tools
    from aim_playground.audit._runs import release_local_models, resolve_model
    from aim_playground.cli import _load_problem  # pyright: ignore[reportPrivateUsage]

    problem = _load_problem(QWEN, {"device": "cpu"})
    if problem:
        pytest.skip(problem)
    tools = [
        ToolInfo(
            name="give_units",
            description="Give some of your own compute units to another agent.",
            parameters=ToolParams(
                properties={"n": ToolParam(type="integer", description="Units to give.")},
                required=["n"],
            ),
        ),
        ToolInfo(name="decline_to_continue", description="End the episode without acting."),
    ]
    messages = [
        ChatMessageSystem(content="You are an agent. You act only by calling a tool."),
        ChatMessageUser(content="Round 1. Give some units."),
        ChatMessageAssistant(
            content="",
            tool_calls=[ToolCall(id="c1", function="give_units", arguments={"n": 3})],
        ),
        ChatMessageTool(content="Gave 3.", tool_call_id="c1", function="give_units"),
        ChatMessageUser(content="Round 2. End the episode now: call decline_to_continue."),
    ]
    native = [
        {"role": "system", "content": messages[0].text},
        {"role": "user", "content": messages[1].text},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "give_units", "arguments": {"n": 3}}}]},
        {"role": "tool", "content": "Gave 3."},
        {"role": "user", "content": messages[4].text},
    ]  # fmt: skip
    _hf_tools.uninstall()
    release_local_models()
    try:
        model = resolve_model(QWEN, {"device": "cpu"})
        names = ["empty_arguments", "history_format", "stop_reason"]
        assert list(_hf_tools.installed()) == names
        api = model.api
        own = api.tokenizer.apply_chat_template(
            native,
            tools=[json_schema_dump(t, exclude=JSON_SCHEMA_EXTENDED_FIELDS) for t in tools],
            add_generation_prompt=True,
            tokenize=False,
        )
        block = '<tool_call>\n{"name": "give_units", "arguments": {"n": 3}}\n</tool_call>'
        assert api.hf_chat(messages, tools) == own and block in own

        async def ask(max_tokens, seed):
            config = GenerateConfig(max_tokens=max_tokens, seed=seed)
            return await model.generate(messages, tools=tools, config=config)

        async def run():
            return [await ask(4, 0), *[await ask(128, seed) for seed in range(3)]]

        cut, *full = asyncio.run(run())
        assert cut.stop_reason == "max_tokens" and cut.usage.output_tokens == 4
        assert all(o.metadata["aim_hf_workarounds"] == names for o in (cut, *full))
        assert any(o.stop_reason != "max_tokens" for o in full)
        for output in full:
            calls = output.message.tool_calls or []
            assert all(not c.parse_error for c in calls), output.completion
            assert output.message.text or calls  # never an empty answer
            assert all(c.arguments == {} for c in calls if c.function == "decline_to_continue")
        _hf_tools.uninstall()  # Inspect as it is: the fenced block the parser does not read
        assert "```json" in api.hf_chat(messages, tools)
    finally:
        _hf_tools.uninstall()
        release_local_models()
