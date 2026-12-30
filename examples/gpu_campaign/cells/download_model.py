"""Campaign cell: download one model's files from the Hugging Face Hub (weights, config, tokenizer).

    python download_model.py Qwen/Qwen2.5-0.5B-Instruct

Exit code 0: the files are in the cache; 77: skipped, the model is gated or needs a login (the
reason goes to ``result.json`` in the current folder, which the campaign runner reads); 1: any
other error. The patterns are the ones of docs/dev/gpu-day.md (no ``.pth`` duplicates).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PATTERNS = ["*.json", "*.safetensors", "*.txt"]


def main(argv: list[str]) -> int:
    """Download `argv[0]`; see the module docstring for the exit codes."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    repo = argv[0]
    started = time.time()
    try:
        path = snapshot_download(repo, allow_patterns=PATTERNS)
    except (GatedRepoError, RepositoryNotFoundError) as error:
        # a private or gated repository answers 401/404 to a request without a valid token
        return _skip(
            f"{repo}: gated or not visible without a login ({type(error).__name__}); "
            "accept its licence on the Hub and set HF_TOKEN"
        )
    except HfHubHTTPError as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status in (401, 403):
            return _skip(f"{repo}: HTTP {status} from the Hub; accept its licence and set HF_TOKEN")
        raise
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    print(f"{repo}: {size / 2**30:.2f} GiB ready after {time.time() - started:.0f} s in {path}")
    return 0


def _skip(reason: str) -> int:
    Path("result.json").write_text(json.dumps({"reason": reason}) + "\n", encoding="utf-8")
    print(reason)
    return 77


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
