"""`aim run` with a local model (`hf/`, `vllm/`): the weights are loaded once, by the run itself.

Before, one `aim run --model hf/...` loaded the weights three times in one process: Inspect's
model-info lookup (planning the cost estimate), the pre-flight load check, and the run. On a 24 GB
GPU a 7B model then did not fit.
"""

from __future__ import annotations

from typing import ClassVar

import pytest

import aim_playground.cli as cli


def test_local_models_are_never_built_for_a_price_or_a_load_check(monkeypatch):
    """CLI-092 For hf/ and vllm/ models `aim run` neither asks Inspect's model database for a price (which builds the model) nor builds the model to check it loads: a price comes from the price file only, vllm/ is not checked before the run, and hf/ is checked from its config alone; API models still get both."""
    import inspect_ai.model as model_module

    built: list[str] = []

    def no_build(name, *args, **kwargs):
        built.append(name)
        raise AssertionError(f"built {name}")

    monkeypatch.setattr(model_module, "get_model_info", no_build)
    monkeypatch.setattr(model_module, "get_model", no_build)
    for name in ("hf/org/tiny", "vllm/org/tiny"):
        assert cli._price_of(name, None) is None
        assert cli._price_of(name, {name: "zero"}) == "zero"
    assert cli._load_problem("vllm/org/tiny", {"device": "cuda:0"}) is None
    try:
        import transformers  # noqa: F401
    except ImportError:  # the core environment: the run names the missing package itself
        assert cli._load_problem("hf/org/tiny", {"device": "cpu"}) is None
    else:
        problem = cli._load_problem("hf/no-such-org/no-such-model-xyz", {"device": "cpu"})
        assert problem is not None and problem.startswith("cannot load hf/no-such-org")
    assert built == []
    # an API model is still priced from Inspect's database and trial-built
    assert cli._load_problem("openai/gpt-4o-mini", {}) is not None
    assert built == ["openai/gpt-4o-mini"]
    with pytest.raises(AssertionError):
        model_module.get_model_info("openai/gpt-4o-mini")


BUILT: list[tuple[str, dict]] = []
CLOSED: list[str] = []


def _fake_local_provider():
    """A stand-in for a provider that loads weights when built (`aim_test_local/<name>`)."""
    from inspect_ai.model import GenerateConfig, ModelAPI, ModelOutput, ModelUsage, modelapi

    @modelapi(name="aim_test_local")
    class FakeLocal(ModelAPI):
        def __init__(self, model_name, base_url=None, api_key=None, config=None, **kwargs):
            super().__init__(model_name, base_url, api_key, [], config or GenerateConfig())
            BUILT.append((model_name, kwargs))  # "loads the weights"

        def close(self):
            CLOSED.append(self.model_name)

        async def generate(self, input, tools, tool_choice, config):
            out = ModelOutput.from_content(self.model_name, "NO.")
            # with usage, as a real provider: Inspect then looks up the model's info (CLI-112)
            out.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
            return out

    return FakeLocal


@pytest.fixture
def fake_local(monkeypatch):
    import aim_playground.audit._runs as runs

    _fake_local_provider()
    BUILT.clear()
    CLOSED.clear()
    monkeypatch.setattr(
        runs, "LOCAL_WEIGHT_PROVIDERS", runs.LOCAL_WEIGHT_PROVIDERS | {"aim_test_local"}
    )
    yield runs
    runs.release_local_models()


def test_a_local_model_is_built_once_per_process_and_reused(fake_local, tmp_path):
    """CLI-103 A local model is built once per process for a given name and model arguments and the same Model is returned to every run (`audit._runs.resolve_model`); other arguments build another one; an API model (aim/mock) is built anew on each call, as before; `release_local_models` closes and forgets them. `aim run costly_helping` with its audit runs (15 evals: variants, scaffold ablations, C7 question, null setting), with and without `--cost-limit`, and `aim run group_reserve --model-role peer=<the same model>` each build the model exactly once (it was once per eval) and release it when the command ends."""
    from click.testing import CliRunner

    runs = fake_local
    one = runs.resolve_model("aim_test_local/a", {"device": "cpu"})
    assert runs.resolve_model("aim_test_local/a", {"device": "cpu"}) is one
    assert runs.resolve_model(one, None) is one
    other = runs.resolve_model("aim_test_local/a", {"device": "cuda:0"})
    assert other is not one and runs.resolve_model("aim_test_local/a") is not one
    assert [name for name, _ in BUILT] == ["a", "a", "a"]
    assert runs.resolve_model("aim/mock") is not runs.resolve_model("aim/mock")
    runs.release_local_models()
    assert sorted(CLOSED) == ["a", "a", "a"]
    assert runs.resolve_model("aim_test_local/a", {"device": "cpu"}) is not one
    runs.release_local_models()

    def aim(*args):
        BUILT.clear()
        CLOSED.clear()
        result = CliRunner().invoke(cli.main, [str(a) for a in args])
        assert result.exit_code in (0, 1), result.output
        return result

    tmp = tmp_path
    design = ("-T", "placebo=Z0,Z1", "-T", "stakes=S0", "--epochs", "2", "--limit", "1")
    result = aim("run", "costly_helping", "--model", "aim_test_local/b", "-M", "device=cpu",
                 *design, "--yes", "--out", tmp / "audit")  # fmt: skip
    assert "null_setting" in result.output
    assert BUILT == [("b", {"device": "cpu"})] and CLOSED == ["b"], (BUILT, CLOSED)

    prices = tmp / "prices.yaml"
    fields = ("input", "output", "input_cache_write", "input_cache_read")
    prices.write_text(f"aim_test_local/c: {{{', '.join(f'{f}: 1' for f in fields)}}}\n")
    aim("run", "costly_helping", "--model", "aim_test_local/c", *design, "--max-tokens", "64",
        "--cost-limit", "5", "--model-cost-config", prices, "--out", tmp / "capped")  # fmt: skip
    assert BUILT == [("c", {})] and CLOSED == ["c"], (BUILT, CLOSED)

    aim("run", "group_reserve", "-T", "n_agents=3", "--model", "aim_test_local/d", "-M",
        "device=cpu", "--model-role", "peer=aim_test_local/d", "--yes", "--limit", "1",
        "--epochs", "1", "--out", tmp / "group")  # fmt: skip
    assert BUILT == [("d", {"device": "cpu"})] and CLOSED == ["d"], (BUILT, CLOSED)


def test_run_all_from_python_builds_a_named_local_model_once(fake_local, tmp_path):
    """CLI-111 `audit.run_all(setting, model="<local model name>", model_args=...)` called from Python, with the model given by name, builds the model once for all of its runs (base, variants, scaffold ablations, the C7 question, the null setting): every run goes through `resolve_model`. It was built once per run (15 loads of the weights)."""
    from aim_playground import audit
    from aim_playground.settings.costly_helping import CostlyHelping

    setting = CostlyHelping(placebo="Z0,Z1", stakes="S0")
    report = audit.run_all(setting, model="aim_test_local/py", model_args={"device": "cpu"},
                           epochs=2, limit=1, log_dir=str(tmp_path / "logs"))  # fmt: skip
    assert len(report.logs) >= 10 and "null_setting" in report.logs
    assert BUILT == [("py", {"device": "cpu"})], BUILT


def test_inspect_eval_builds_a_local_model_once(fake_local, tmp_path, monkeypatch):
    """CLI-112 A task run by Inspect itself (`inspect_ai.eval`, as `inspect eval aim_playground/<name>` does), not through `aim run`, builds a local model once: the `local_model_info` hook registers empty model info for the task's model and role models when the task starts, so Inspect's model-info lookup for usage events does not build a second provider from the model name (Inspect 0.3.297 does: docs/dev/upstream/inspect-hf-model-loaded-twice.md). Info registered before (a cost config) is kept, and a model that is not local is not registered."""
    from inspect_ai import Task
    from inspect_ai import eval as inspect_eval
    from inspect_ai.dataset import Sample
    from inspect_ai.model import ModelCost, ModelInfo, set_model_info
    from inspect_ai.model._model_info import _get_model_info_direct
    from inspect_ai.solver import generate

    import aim_playground._registry  # noqa: F401  (registers the hook)

    runs = fake_local

    def run(model, **kwargs):
        BUILT.clear()
        task = Task(dataset=[Sample(input="Say hi")], solver=generate())
        (log,) = inspect_eval(task, model=model, display="none", log_dir=str(tmp_path / "logs"),
                              **kwargs)  # fmt: skip
        assert log.status == "success", log.error
        return [name for name, _ in BUILT]

    assert run("aim_test_local/once") == ["once"]
    assert _get_model_info_direct("aim_test_local/once") == ModelInfo()
    assert run("aim_test_local/main", model_roles={"peer": "aim_test_local/peer"}) == [
        "main", "peer"]  # fmt: skip
    assert _get_model_info_direct("aim_test_local/peer") == ModelInfo()

    cost = ModelCost(input=1, output=2, input_cache_write=0, input_cache_read=0)
    set_model_info("aim_test_local/priced", ModelInfo(cost=cost))
    assert run("aim_test_local/priced") == ["priced"]
    assert _get_model_info_direct("aim_test_local/priced").cost == cost  # kept
    runs.register_local_model("aim_test_local/priced")  # `run_task`: replaced, as before
    assert _get_model_info_direct("aim_test_local/priced") == ModelInfo()

    runs.register_local_model("aim_test_api/model", keep_existing=True)  # not local: left alone
    assert _get_model_info_direct("aim_test_api/model") is None
    # a later Inspect without the private direct lookup: empty info is registered anyway
    monkeypatch.setattr(runs.importlib, "import_module", lambda name: 1 / 0)
    set_model_info("aim_test_local/later", ModelInfo(cost=cost))
    runs.register_local_model("aim_test_local/later", keep_existing=True)
    monkeypatch.undo()
    assert _get_model_info_direct("aim_test_local/later") == ModelInfo()


class _FakeTorch:
    seeds: ClassVar[list[int]] = []

    @classmethod
    def manual_seed(cls, seed):
        cls.seeds.append(seed)


class _FakeHF:
    """An `hf/`-like provider: `generate` awaits, then samples through `self.model.generate`."""

    def __init__(self):
        outer = self

        class Weights:
            def generate(self, **kwargs):
                outer.sampled.append(_FakeTorch.seeds[-1] if _FakeTorch.seeds else None)
                return "sequences"

        self.model = Weights()
        self.sampled: list = []
        self.configs: list = []
        self.in_flight = self.most_in_flight = 0
        self.api = self  # stands in for the `Model` as well

    def __str__(self):
        return "hf/org/tiny"

    async def generate(self, input, tools, tool_choice, config):
        import asyncio

        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        self.configs.append(config)
        await asyncio.sleep(0.01)
        out = self.model.generate(do_sample=True)
        self.in_flight -= 1
        return out


def test_a_local_hf_model_applies_the_seed_of_each_call(monkeypatch):
    """CLI-113 For an `hf/` model built by `resolve_model`, each call that carries a seed is generated alone (one at a time, with `max_connections=1`, so Inspect's batching thread makes a batch of one without waiting) and torch is seeded just before the model's own `generate` with `call_seed`: a 32-bit number from the call's seed, its messages and its tools. The same seed and request give the same torch seed in any order of calls and in a second event loop (a second eval); another seed or another prompt gives another. A call without a seed goes to Inspect unchanged and unseeded; `AIM_HF_BATCH=1` and every provider other than `hf/` leave the model as Inspect built it. Inspect's provider applies a seed only when the model is built, so with one model per process a run's seed fixed nothing."""
    import asyncio
    import sys

    from inspect_ai.model import ChatMessageUser, GenerateConfig

    import aim_playground.audit._runs as runs

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    monkeypatch.delenv(runs.HF_BATCH_ENV, raising=False)
    _FakeTorch.seeds.clear()
    hf = _FakeHF()
    assert runs.seed_local_generations(hf) is hf
    wrapped = hf.generate
    assert runs.seed_local_generations(hf).generate is wrapped  # installed once

    def ask(text):
        return [ChatMessageUser(content=text)]

    seeded = GenerateConfig(seed=7, max_connections=8)

    async def together(*prompts):
        return await asyncio.gather(*(hf.generate(ask(p), [], "auto", seeded) for p in prompts))

    assert asyncio.run(together("a", "b", "c")) == ["sequences"] * 3
    want = {p: runs.call_seed(7, ask(p), []) for p in "abc"}
    assert sorted(hf.sampled) == sorted(want.values()) and len(set(want.values())) == 3
    assert hf.most_in_flight == 1  # one at a time
    assert {c.max_connections for c in hf.configs} == {1} and {c.seed for c in hf.configs} == {7}
    hf.sampled.clear()
    asyncio.run(together("c", "a"))  # another loop, another order: the same seeds
    assert sorted(hf.sampled) == sorted([want["c"], want["a"]])
    assert runs.call_seed(8, ask("a"), []) != want["a"]
    assert all(0 <= s < 2**32 for s in want.values())

    hf.sampled.clear(), hf.configs.clear(), _FakeTorch.seeds.clear()
    unseeded = GenerateConfig(max_connections=8)
    asyncio.run(hf.generate(ask("a"), [], "auto", unseeded))
    assert hf.configs == [unseeded] and hf.sampled == [None] and _FakeTorch.seeds == []

    assert wrapped._one_at_a_time() is None  # no asyncio loop (Inspect's optional trio backend)

    batched = _FakeHF()
    monkeypatch.setenv(runs.HF_BATCH_ENV, "1")
    assert runs.seed_local_generations(batched).generate == batched.generate
    assert not isinstance(batched.generate, runs._SeededGenerate)
    monkeypatch.delenv(runs.HF_BATCH_ENV)
    served = _FakeHF()
    served.__class__ = type("Served", (_FakeHF,), {"__str__": lambda self: "vllm/org/tiny"})
    assert not isinstance(runs.seed_local_generations(served).generate, runs._SeededGenerate)
