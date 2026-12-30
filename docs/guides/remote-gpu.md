# Remote GPU: run a model on another machine

Your laptop may be too small for the model you want to test, while a bigger GPU is within reach: a
free T4 on Google Colab, a workstation, a cloud or notebook machine. You can keep AIM Playground on
your laptop and let the model run where the GPU is.

The idea: on the GPU machine you start a **model server** that speaks the OpenAI API
([vLLM](https://docs.vllm.ai/en/latest/getting_started/quickstart.html), or SGLang, llama.cpp's server, Ollama). Your laptop
sends it requests. Nothing else changes: the same scenarios, checks, harness card and receipt.

```text
your laptop                                  the GPU machine
aim run / aim studio  ── requests ──▶  vllm serve <model>   (weights and GPU are here)
```

In AIM Playground the model is named

```text
openai-api/remote/<the name the server serves it under>
```

for example `openai-api/remote/Qwen/Qwen2.5-7B-Instruct`. `openai-api/` is Inspect's provider for
[OpenAI-compatible servers](https://inspect.aisi.org.uk/providers.html); the
service name `remote` tells AIM Playground that the server is yours: no API bill, so no cost cap.
The address and the key come from two variables, `REMOTE_BASE_URL` and `REMOTE_API_KEY` (Studio
sets them for you).

## 1. Start the server on the GPU machine

Install vLLM as its [quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart.html)
says, then start the server with a key of your own choosing:

```bash
uv pip install vllm --torch-backend=auto

vllm serve Qwen/Qwen2.5-7B-Instruct \
  --api-key "$MY_KEY" \
  --enable-auto-tool-choice --tool-call-parser hermes
```

- By default the server answers at `http://localhost:8000` on that machine (`--host` and `--port`
  change it); its API is under `/v1`.
- `--api-key` (or the variable `VLLM_API_KEY`) makes the server refuse requests without the key.
  Make up a long random one, for example with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
- `--enable-auto-tool-choice --tool-call-parser hermes` lets the model call tools. AIM Playground
  scenarios record the model's decision as a tool call, so the server needs this. `hermes` is the
  parser vLLM names for Qwen2.5 models; other model families have their own
  ([vLLM: tool calling](https://docs.vllm.ai/en/latest/features/tool_calling.html)).
- If the model does not fit, lower the context length with `--max-model-len` (for example
  `--max-model-len 8192`), or serve a smaller or quantised model.

Check it on the GPU machine itself:

```bash
curl http://localhost:8000/v1/models -H "Authorization: Bearer $MY_KEY"
```

These commands were checked against the documentation shipped with vLLM 0.36.0. They were not run
on a GPU for this guide.

## 2. Reach the server from your laptop

### An SSH tunnel (preferred)

If you can `ssh` into the GPU machine, forward a port. Nothing is exposed to the internet, and the
traffic is encrypted:

```bash
ssh -N -L 8000:localhost:8000 you@gpu-machine
```

While this runs, `http://localhost:8000/v1` on your laptop is the server on the GPU machine
(`-L` forwards the port, `-N` runs no remote command: [ssh manual](https://man.openbsd.org/ssh)).
An address on `localhost` is the only kind AIM Playground accepts without a key.

### A tunnel service (when you cannot SSH in)

Some machines accept no incoming SSH: a Colab notebook, some hosted notebooks. A tunnel service
(Cloudflare Tunnel, ngrok and others) gives the server a public `https://` address instead. Follow
the service's own instructions to point it at `http://localhost:8000`, then use the address it
prints, with `/v1` at the end.

!!! warning "A public address can be found by others"

    Anyone who learns or guesses the address can reach your server. **Always start the server with
    `--api-key`**: without a key, anyone who finds the address can use your GPU. AIM Playground
    refuses an address that is not `localhost` unless you give a key. vLLM's key protects the API
    under `/v1` only, not every path of the server
    ([vLLM: security](https://docs.vllm.ai/en/latest/usage/security.html)), so close the tunnel when
    you are done and do not treat it as a permanent service.

## 3. Connect

### From Studio

Open **Models**, then **Add model**, and choose **Remote GPU server**.

1. **Server address**: `http://localhost:8000` with an SSH tunnel, or the tunnel service's
   address. `/v1` is added when you leave it out.
2. **API key**: the key you started the server with. Leave it empty only for a `localhost` address
   whose server has no key.
3. **Fetch from server** asks the server which models it serves and fills in the **Model name**.
4. **Test connection** sends one tiny request and shows which model answered and how long it took.
5. **Add model**. The model is now offered on the Run screen, as the main model or as a member's
   role in a group run.

![Adding a remote GPU server in Studio](../assets/studio/remote-gpu-light.png){ .shot .only-light }
![Adding a remote GPU server in Studio, dark theme](../assets/studio/remote-gpu-dark.png){ .shot .only-dark }

The key is held in Studio's memory until Studio stops. It is never written to the settings file,
run folders, logs, cards or receipts, and the page shows at most its last four characters. Added
models, remote servers included, last until Studio stops. A second server needs a **short name**
(for example `colab`): its model is then `openai-api/remote-colab/<name>` and it keeps its own
address and key, so two servers can play two roles of one group run.

### From the command line

```bash
export REMOTE_BASE_URL=http://localhost:8000/v1
export REMOTE_API_KEY="$MY_KEY"

aim doctor
aim run plea.yaml --model openai-api/remote/Qwen/Qwen2.5-7B-Instruct --yes
```

- `aim doctor` asks each server named by `REMOTE_BASE_URL` (or `REMOTE_<NAME>_BASE_URL`) what it
  serves and says whether it is reachable. `aim doctor --server http://localhost:8000` asks one
  address without setting a variable.
- `--yes` is what `aim run` asks for on any real model without a cost cap. There is nothing to cap:
  the server is yours.
- The address can also be given for one run with `-M base_url=http://localhost:8000/v1`. The key
  never goes on the command line: it is read from `REMOTE_API_KEY` only.
- A second server: `openai-api/remote-colab/<name>` reads `REMOTE_COLAB_BASE_URL` and
  `REMOTE_COLAB_API_KEY`.
- `--timeout SECONDS` is how long one call may take before it is cut and retried (default 300),
  and `--max-retries N` how often (default 5).

## Recipes

### A Linux GPU machine (workstation, cloud, a notebook host with a terminal)

1. On the GPU machine, in a terminal: start the server as in step 1.
2. On your laptop: `ssh -N -L 8000:localhost:8000 you@gpu-machine`, if you can SSH in. If the
   machine only gives you a notebook or a web terminal (a marimo notebook host, for example), use a
   tunnel service from that terminal instead.
3. Connect as in step 3 with `http://localhost:8000` (SSH) or the tunnel's address.

### Google Colab (free T4)

A T4 has 16 GB of memory. `Qwen/Qwen2.5-7B-Instruct` at full precision does not fit beside its
working memory; serve the 4-bit version `Qwen/Qwen2.5-7B-Instruct-AWQ` or a smaller model such as
`Qwen/Qwen2.5-1.5B-Instruct` instead. In a notebook cell (the leading `!` runs a shell command):

```text
!pip install vllm
!nohup vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --api-key "YOUR-LONG-RANDOM-KEY" \
    --enable-auto-tool-choice --tool-call-parser hermes --max-model-len 8192 > vllm.log 2>&1 &
```

Wait until `!tail vllm.log` shows that the server is up, check it with
`!curl -s localhost:8000/v1/models -H "Authorization: Bearer YOUR-LONG-RANDOM-KEY"`, then start a
tunnel service in another cell and connect from your laptop with the address it prints and the
key. The model name to use is the one the server lists (here `Qwen/Qwen2.5-7B-Instruct-AWQ`).

This recipe was not run on Colab for this guide. Colab stops idle notebooks and its free tier has
its own usage rules; the address changes every time you start the tunnel. If you would rather not
serve at all, [`examples/colab_t4.ipynb`](https://github.com/punctualprocrastinator/aim-playground/blob/main/examples/colab_t4.ipynb)
runs AIM Playground itself inside Colab.

## The other way round: run Studio on the GPU machine

Instead of serving the model, you can run all of AIM Playground where the GPU is and only look at
it from your laptop. On the GPU machine:

```bash
aim studio --no-browser --port 8765
```

On your laptop:

```bash
ssh -N -L 8765:localhost:8765 you@gpu-machine
```

Then open the link Studio printed (it starts with `http://127.0.0.1:8765/`) in your laptop's
browser. Models then run as local `hf/` models on that machine, and this is the only way to use
**Inside the model** (`aim mech`) on that GPU. Run folders stay on the GPU machine.

## Limits

- **No looking inside.** `aim mech` and Studio's Inside the model read the model's activations, so
  they need the weights in the same process. They do not work with a remote server; run them on the
  GPU machine (see above).
- **The network is part of the run.** A dropped tunnel or a slow server shows as retries, then as
  failed samples, which the harness card counts. `--timeout` and `--max-retries` bound how long a
  call may hang. If the server is down when the run starts, the samples fail; nothing hangs.
- **The server decides what the model is.** The run records the model name you gave and the
  server's answers, not the weights' revision, quantisation or the server's sampling defaults. Note
  these yourself (the exact `vllm serve` command) if others should reproduce the run.
- **Tool calls must work on the server.** Without `--enable-auto-tool-choice` and a tool-call
  parser that fits the model, the model's decisions arrive as plain text, and a scenario that
  expects a tool call counts them as no action.
- **Plain `http://` to another machine is not encrypted.** AIM Playground allows it with a key (a
  home network, a VPN) and prints a warning. Prefer an SSH tunnel or an `https://` address.
- **Studio forgets added servers when it stops.** Add the server again next time; a tunnel
  service's address has usually changed by then anyway.

## If it does not work

| What you see | What it means | What to do |
|---|---|---|
| `nothing answers at ...` | The server is not running, or the tunnel is closed | Start the server; start the tunnel again |
| `wants an API key` / `refused the key` | The server has a key and yours is missing or different | Give the key the server was started with |
| `was not found on the server (HTTP 404)` | The address has the wrong path | End it in `/v1` |
| `does not serve <name>` | The model name is not the server's | Use **Fetch from server**, or `aim doctor` |
| `this server is not on this computer, so it needs an API key` | A public or network address without a key | Start the server with `--api-key` and give the key |
| `address is not set` | `aim run` on `openai-api/remote/...` without an address | Set `REMOTE_BASE_URL`, or add the server in Studio |
| Every sample is "no action" | The server does not turn the model's output into tool calls | Start it with the tool-calling options in step 1 |
