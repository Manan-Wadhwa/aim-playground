"""The Remote GPU server flow in a real browser (Chromium via Playwright), with screenshots.

Skipped when no Chromium is available. Screenshots go to ``$AIM_STUDIO_SCREENSHOTS`` (else a
temp folder) as ``remote-gpu-*.png``. The server is `_remote_server.FakeModelServer`.
"""

from __future__ import annotations

import os
import threading
import time
import warnings
from pathlib import Path

import pytest
from _remote_server import SERVED, FakeModelServer
from _studio import write_template

pytest.importorskip("starlette", reason="needs the [studio] extra")
pytest.importorskip("uvicorn", reason="needs the [studio] extra")
pytest.importorskip("openai", reason="Inspect's openai-api provider needs the [openai] extra")
playwright_api = pytest.importorskip("playwright.sync_api", reason="needs playwright")

pytestmark = pytest.mark.slow

KEY = "aimtest-LEAKCANARY-0123456789-abcdef"  # a fake key that must never surface
MODEL = f"openai-api/remote/{SERVED}"
VIEWPORT = {"width": 1440, "height": 900}


def _browser(pw):
    last: Exception | None = None
    for path in (None, os.environ.get("AIM_STUDIO_CHROMIUM"), "/opt/pw-browsers/chromium"):
        if path is not None and not Path(path).exists():
            continue
        try:
            return pw.chromium.launch(**({"executable_path": path} if path else {}))
        except Exception as error:
            last = error
    pytest.skip(f"no Chromium for Playwright ({last})")


def _serve(workspace: Path, runs_root: Path):
    import uvicorn

    from aim_playground.studio._app import StudioConfig, create_app
    from aim_playground.studio._security import Gate, new_token
    from aim_playground.studio._server import free_port

    port, token = free_port(), new_token()
    config = StudioConfig(workspace=workspace, runs_root=runs_root, gate=Gate(token=token, port=port),
                          settings_path=workspace / "config" / "studio.json")  # fmt: skip
    server = uvicorn.Server(uvicorn.Config(create_app(config), host="127.0.0.1", port=port,
                                           log_level="warning", lifespan="on"))  # fmt: skip
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    end = time.time() + 20
    while not server.started:
        assert time.time() < end, "the studio server did not start"
        time.sleep(0.05)
    return server, thread, f"http://127.0.0.1:{port}", token


def _shot(page, shots: Path, name: str, anchor) -> None:
    anchor.scroll_into_view_if_needed()
    page.evaluate("el => window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - 24)",
                  anchor.element_handle())  # fmt: skip
    page.wait_for_timeout(200)
    path = shots / f"{name}.png"
    page.screenshot(path=str(path))
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - Pillow comes with the docs toolchain
        return
    with Image.open(path) as image:
        image.convert("RGB").quantize(colors=256, method=Image.Quantize.FASTOCTREE).save(
            path, optimize=True
        )


def test_remote_gpu_flow_in_the_browser(tmp_path):
    """STUDIO-103 In a real browser at desktop width, in light and dark: Models > Add model > Remote GPU server shows the address, model name, key and short-name fields with the limits in plain words and exactly one filled button (Add model); Fetch from server fills the model name from the server; Test connection reports the model and the latency; a wrong key is explained on the page; Add model lists the server with its key's last four characters only; the Run screen then offers the model, says it has no API bill, hides the cost cap, and runs it to a sealed run; the key is never in the page and no console error is logged."""
    expect = playwright_api.expect
    workspace = tmp_path / "ws"
    write_template(workspace / "scenarios")
    shots = Path(os.environ.get("AIM_STUDIO_SCREENSHOTS") or tmp_path / "shots")
    shots.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        server, thread, base, token = _serve(workspace, tmp_path / "runs")
    try:
        with FakeModelServer(key=KEY) as gpu, playwright_api.sync_playwright() as pw:
            browser = _browser(pw)
            for theme in ("light", "dark"):
                context = browser.new_context(viewport=VIEWPORT, color_scheme=theme)
                page = context.new_page()
                errors: list[str] = []
                page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
                page.on("console", lambda m, errors=errors: errors.append(m.text) if m.type == "error" else None)  # fmt: skip
                page.goto(f"{base}/?token={token}")
                page.goto(f"{base}/#/models")
                main = page.locator("main")
                section = main.locator("section[aria-labelledby='add-h']")
                expect(section.get_by_role("heading", name="Your models")).to_be_visible(
                    timeout=30_000
                )
                if not section.get_by_label("Provider", exact=True).is_visible():
                    section.locator("summary").click()
                section.get_by_label("Provider", exact=True).select_option("remote")
                address = section.get_by_label("Server address")
                expect(address).to_be_visible()
                expect(section.get_by_text("only sends it requests")).to_be_visible()
                expect(section.get_by_text("anyone who finds it can use your GPU")).to_be_visible()
                expect(
                    section.get_by_text("Inside the model needs the model's weights")
                ).to_be_visible()
                expect(section.get_by_label("Base URL")).to_be_hidden()
                expect(section.locator("fieldset", has_text="Prices")).to_be_hidden()
                assert section.locator("button.primary:visible").count() == 1  # one filled button
                # a wrong key is explained on the page, not in the console
                address.fill(gpu.base_url.removesuffix("/v1"))
                section.get_by_label("API key", exact=False).first.fill("wrong-key-0123456789")
                section.get_by_role("button", name="Fetch from server").click()
                expect(section.get_by_role("alert")).to_contain_text("refused the key")
                section.get_by_label("API key", exact=False).first.fill(KEY)
                section.get_by_role("button", name="Fetch from server").click()
                expect(section.get_by_text(f"serves: {SERVED}")).to_be_visible()
                expect(section.get_by_label("Model name")).to_have_value(SERVED)
                section.get_by_role("button", name="Test connection", exact=True).click()
                expect(section.get_by_text("answered one small request in")).to_be_visible()
                _shot(page, shots, f"remote-gpu-form-{theme}", section.locator("details"))
                section.get_by_role("button", name="Add model", exact=True).click()
                row = section.locator("tbody tr", has_text=MODEL)
                expect(row).to_be_visible()
                expect(row).to_contain_text(f"saved, ends in …{KEY[-4:]}")
                expect(row).to_contain_text("Remote GPU server")
                row.get_by_role("button", name="Test connection").click()
                expect(section.get_by_text("answered one small request in")).to_be_visible()
                _shot(page, shots, f"remote-gpu-added-{theme}", section)
                assert KEY not in page.content() and KEY[:-4] not in page.content()
                # Run: the model is offered, has no API bill, needs no cap, and runs
                row.get_by_role("link", name="Use for a run").click()
                expect(main.get_by_role("button", name="Start run")).to_be_visible()
                expect(main.get_by_label("Model", exact=False).first).to_have_value(MODEL)
                expect(main.get_by_text("on your own GPU server: no API bill")).to_be_visible()
                expect(main.get_by_label("Cost cap (US dollars)", exact=False)).to_be_hidden()
                main.get_by_label("Epochs").fill("1")
                main.get_by_label("Design only", exact=False).check()
                main.get_by_role("button", name="Plan and estimate").click()
                expect(main.get_by_text("no API bill.").last).to_be_visible(timeout=60_000)
                _shot(page, shots, f"remote-gpu-run-{theme}", main.locator("h1").first)
                if theme == "light":
                    before = len(gpu.chats())
                    main.get_by_role("button", name="Start run").click()
                    expect(main.get_by_text("Finished: every check that ran passed")).to_be_visible(
                        timeout=180_000
                    )
                    assert len(gpu.chats()) - before == 8
                    assert KEY not in page.content()
                assert not errors, errors
                context.close()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=20)
    for name in ("form", "added", "run"):
        for theme in ("light", "dark"):
            assert (shots / f"remote-gpu-{name}-{theme}.png").stat().st_size > 5000
