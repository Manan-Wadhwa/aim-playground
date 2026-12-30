"""Counts model weight loads and GPU memory in every Python process of a campaign cell.

`run_campaign.py` puts this folder first on ``PYTHONPATH`` and sets ``AIM_CAMPAIGN_STATS_DIR``.
Python imports a module named ``sitecustomize`` at start-up, so this file then runs in the cell's
process and in every Python process it starts (a studio job, a notebook kernel). It changes
nothing about what those processes do. It records, in ``<stats dir>/<pid>.json``:

- ``loads``: one entry per call of ``transformers.PreTrainedModel.from_pretrained`` (every
  ``AutoModel...from_pretrained`` ends there), with the model name and the innermost calling
  frames. A run that loads the same weights more than once shows up as more than one entry (the
  check of CLI-093, from outside).
- ``cuda_peak_bytes``: ``torch.cuda.max_memory_allocated()`` summed over the devices, sampled
  every two seconds once torch has initialised CUDA; ``null`` on a CPU.
- ``rss_peak_kb``: the peak resident memory of the process (``resource.getrusage``).

The file is rewritten at every load and every sample, never only at exit: `aim run` ends its
process without the interpreter's teardown. Without ``AIM_CAMPAIGN_STATS_DIR`` nothing happens.
Any other ``sitecustomize`` on the path (Colab has one) still runs.
"""

from __future__ import annotations

import contextlib
import importlib.abc
import importlib.util
import json
import os
import sys
import threading
import time
import traceback
from typing import Any

_DIR = os.environ.get("AIM_CAMPAIGN_STATS_DIR")
_TARGET = "transformers.modeling_utils"
_STATE: dict[str, Any] = {"loads": [], "cuda_peak_bytes": None, "rss_peak_kb": None}
_LOCK = threading.Lock()


def _chain() -> None:
    """Run the next ``sitecustomize`` on the path, which this one would otherwise hide."""
    here = os.path.dirname(os.path.abspath(__file__))
    for entry in sys.path:
        folder = os.path.abspath(entry or os.getcwd())
        candidate = os.path.join(folder, "sitecustomize.py")
        if folder == here or not os.path.isfile(candidate):
            continue
        spec = importlib.util.spec_from_file_location("_chained_sitecustomize", candidate)
        if spec is not None and spec.loader is not None:
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
        return


def _sample() -> None:
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_initialized():
            peak = sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count()))
            _STATE["cuda_peak_bytes"] = max(int(peak), _STATE["cuda_peak_bytes"] or 0)
    except Exception:  # noqa: S110 - a failed sample must never disturb the cell
        pass
    try:
        import resource

        _STATE["rss_peak_kb"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:  # noqa: S110 - no `resource` on Windows
        pass


def _write() -> None:
    if not _DIR:
        return
    with _LOCK:
        _sample()
        try:
            os.makedirs(_DIR, exist_ok=True)
            path = os.path.join(_DIR, f"{os.getpid()}.json")
            temp = f"{path}.tmp"
            with open(temp, "w", encoding="utf-8") as handle:
                json.dump({"pid": os.getpid(), "argv": sys.argv[:6], **_STATE}, handle)
            os.replace(temp, path)
        except OSError:
            pass


def _caller() -> list[str]:
    """Who asked for the weights: the innermost frames outside transformers and this hook."""
    frames: list[str] = []
    for frame in traceback.extract_stack(limit=60)[:-2]:
        name = frame.filename.replace(os.sep, "/")
        if "/transformers/" in name or name == __file__.replace(os.sep, "/"):
            continue
        for root in ("/site-packages/", "/src/"):
            if root in name:
                short = name.rsplit(root, 1)[1]
                break
        else:
            short = "/".join(name.split("/")[-3:])
        frames.append(f"{short}:{frame.lineno} {frame.name}")
    return frames[-8:]


def _patch(module: Any) -> None:
    cls = getattr(module, "PreTrainedModel", None)
    raw = cls.__dict__.get("from_pretrained") if cls is not None else None
    real = getattr(raw, "__func__", None)
    if real is None or getattr(real, "_aim_campaign", False):
        return

    def counted(klass: Any, *args: Any, **kwargs: Any) -> Any:
        name = args[0] if args else kwargs.get("pretrained_model_name_or_path", "?")
        _STATE["loads"].append(
            {"model": str(name), "class": klass.__name__, "t": time.time(), "caller": _caller()}
        )
        _write()
        try:
            return real(klass, *args, **kwargs)
        finally:
            _write()

    counted._aim_campaign = True  # type: ignore[attr-defined]
    cls.from_pretrained = classmethod(counted)


class _Finder(importlib.abc.MetaPathFinder):
    """Patches `_TARGET` right after it is imported, whoever imports it."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname != _TARGET:
            return None
        sys.meta_path.remove(self)  # one shot; also lets the real finders answer below
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        execute = loader.exec_module

        def exec_module(module: Any) -> None:
            execute(module)
            with contextlib.suppress(Exception):  # counting is best effort
                _patch(module)

        loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


def _sampler() -> None:
    while True:
        time.sleep(2.0)
        if "torch" in sys.modules:
            _write()


if _DIR:
    with contextlib.suppress(Exception):  # never break the process being measured
        sys.meta_path.insert(0, _Finder())
        threading.Thread(target=_sampler, name="aim-campaign-stats", daemon=True).start()
        _write()
with contextlib.suppress(
    Exception
):  # a broken foreign sitecustomize is not this campaign's business
    _chain()
