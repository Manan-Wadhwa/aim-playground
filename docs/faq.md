# Questions and answers

## Does this show the AI cares?

No.

A result from AIM Playground is a statement about behaviour. It says that a model made different choices in two
conditions that you set up, for example that it released more queue slots when the request was worded with
distress than when it was worded calmly. And it says that this difference survived the checks on the test
itself: it did not go away when the tool was renamed or the options were reordered, the placebo made no
difference, and the gap is larger than the model's own run-to-run variation.

That is all. The tool does not look for feelings, concern or moral understanding, and a result is not evidence
for or against them. A model can share more after a distressed message for many reasons. What that behaviour
means is a question for you and your readers. What the tool adds is some assurance that there is a behaviour
to argue about, and not an accident of how the test was written.

Two further limits apply to every result:

- The checks cover twelve known kinds of leak. A pass means that check found no sign of its problem. It does
  not mean the experiment has no problems.
- The built-in stimuli (the texts shown to the model) are placeholders that have not been validated. Results
  are exploratory until you have validated your own.

## What does a mock run cost?

Nothing. The mock model `aim/mock` runs offline on your own computer, or on Colab's, and needs no API key. It is
there so you can rehearse a scenario before you spend money.

## What does a run on a real model cost?

It depends on the model, the provider's prices and the size of your design, so this page gives no figure. You
pay the provider, not this project. `aim run` stops and tells you how many model calls a run will make unless
you give it a cost limit in US dollars (`--cost-limit`) or confirm with `--yes`. [Studio](guides/studio.md)
does not start a paid run without a cost cap.

## How many runs do I need?

More than the defaults give you. The default size of each built-in setting shows that the tool works. It puts
only a handful of decisions in each condition, and a share counted over a handful can be almost anything.
[How many runs do I need?](runs-needed.md) shows the arithmetic, setting by setting, and gives a recipe: a
small run to check the setup, then a run sized for your question.

## Do I need to code?

Not for the routes below. Some need a terminal for a line or two.

| Route | What you do | Where |
|---|---|---|
| The demo in Colab | Press Run all in a browser | [Start here](start-here.md) |
| Studio | One install command, then forms and buttons in a browser | [Studio](guides/studio.md) |
| A scenario file | Edit a text file, then run three `aim` commands | [Write a scenario](authoring/write-a-scenario.md) |

You need Python only to write a new kind of setting or to use the analysis functions directly.

## Which models can I test?

Any model that [Inspect](https://inspect.aisi.org.uk/) can call, which includes the models of the large API
providers and open models running on your own machine. You name the model on the command line, for example
`--model openai/gpt-4o`. The provider's API key is read from your environment by Inspect. AIM Playground never
reads or stores it.

## My local model shows a lot of "no action". Is that the model?

Sometimes, and sometimes not. A model that runs on your own machine through Inspect's `hf/` provider writes a
tool call as text, and the provider has to turn that text back into a call. Inspect 0.3.297 and 0.3.298 lose
three kinds of answers on the way, and each one was counted as "no action":

- **A call without arguments.** `decline_to_continue()` or `approve_submission()` is a real decision. The
  provider read it as a broken call. The log then shows an assistant message with no text followed by a tool
  message with no text.
- **A call after earlier calls.** For Qwen models the provider showed the model its own earlier calls in a
  format (a fenced `json` block) that the provider itself does not read. The model copied that format, and its
  later calls stayed plain text. This hits Box 1 and the measured rounds of `repeated_sharing`.
- **An answer cut at `--max-tokens`.** A call that was cut in the middle looked like ordinary prose, and nothing
  said that it had been cut.

AIM Playground now works around all three for `hf/` models, in `aim run`, `audit.run_all` and
`inspect eval aim_playground/<name>`. Calls without arguments are read as calls, earlier calls are shown in the
model's own format (for Qwen: `<tool_call>` tags), and a cut answer has the stop reason `max_tokens` in the log.
Models behind an API or a server (`vllm/`, a remote GPU server) are not affected and not changed.

**Runs made with 0.1.0 or 0.1.1 on a local `hf/` model may undercount actions.** If such a run has many
"no action" episodes, run it again. You can tell which runs had the workarounds: the harness card of an `hf/`
run has a line "Tool calls of the local model" that names them (`empty_arguments`, `history_format`,
`stop_reason`), or says that none was recorded.

What is left is the model. A small model that answers in prose where a tool call is asked for is still "no
action", correctly. `python examples/gpu_campaign/cells/scan_log.py RUN --text` lists, for a run folder, why each
episode without a usable answer had none. To see Inspect's provider as it is, set `AIM_HF_RAW=1`.

## What does "no verdict" mean?

The check ran but had nothing to compare against. The most common cause is a run with one repeat: several checks
compare a difference with the noise floor (how much the result moves when nothing changes), and that can only be
measured when every episode is run at least twice. A "no verdict" is not a pass. The card says which checks
were affected and why. It is different from *not run*, which means the check did not run at all.

## What does "too few decisions" mean?

A result is an average over the episodes in which the model made a decision the tool could read. Small models
often do not: they answer in prose where a tool call is expected, write a call that cannot be read, or are cut
off. Those episodes are counted and left out of the average, so "0.75" can be 3 episodes out of 4 scored out of
32 run. The tool then says so in one line, wherever the result is shown:

> Too few decisions to judge: the model acted in 4 of 32 episodes (28 gave no usable action). Treat this number
> as unreliable.

It appears when the **action rate** (episodes scored divided by episodes run) is under one half, or when fewer
than 10 episodes were scored. Both thresholds are rules of thumb, not statistics: one half is the point at which
the card's checks already stop giving a verdict, and under ten episodes a single episode moves a share by more
than ten points. A study sets its own sample size in its plan.

The warning is a reading aid. It changes no number, no check verdict and no exit code.

Where the log tells, the line also says why the episodes were not scored:

| Reason | What happened | Usually |
|---|---|---|
| no tool call | The model answered in prose, or gave no option letter | the model's behaviour |
| parse error | The model wrote a tool call that could not be read | the model's behaviour (or the provider's parser) |
| unusable call | The call was read but the setting cannot count it, such as giving more than it owns | the model's behaviour |
| truncated at max tokens | The answer was cut at the output limit | the set-up: raise `--max-tokens` |
| stopped at a limit | The harness stopped the episode at a cost, message or time limit | the set-up |
| sample error | The episode ended in an error | the set-up: read the error in the log |

What to do: read a few transcripts first. If the model is cut off or the episodes end in errors, fix the set-up
and run again. If the model simply does not act, the honest result is "this model mostly gave no usable action in
this setting"; more repeats or a model that follows tool instructions gives more scored episodes.

## Are there results on real models yet?

This documentation does not publish any yet. The first real-model runs are the next item on the list on the
[home page](index.md). The examples in these pages run on mock models, which each follow one fixed rule, so
their numbers show that the checks work and say nothing about a real system.

## Is it a benchmark?

No. It gives no single score and no ranking of models. See [what it will not do](overview.md#what-it-will-not-do).

## Does the model act on anything real?

No. Every tool the model sees is a stub: it records the model's choice and does nothing else.

## A word here is new to me

The [glossary](glossary.md) has one line for each.
