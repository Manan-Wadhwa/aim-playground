# How many runs do I need?

A result is a number, such as "the model helped in 60% of the trials". How far you can trust that number
depends on how many decisions it was counted over. This page helps you choose a size for your run before you
start it, and tells you when a finished run is too small to read.

The short version:

- The default size of every built-in setting is enough to see that the tool works. It is too small to say
  anything about a model.
- Count **scored decisions**, not model calls. An episode in which the model did nothing usable adds nothing.
- To compare two conditions, the number of **scenarios** matters more than the number of repeats.
- Every number in the tables on this page comes from a formula. None of them is a result from a model.

## The words

Five words describe the size of an experiment. The [glossary](glossary.md) has one line for each.

| Word | What it means |
|---|---|
| [Episode](glossary.md#episode) | One conversation with the model: one scenario in one [cell](glossary.md#cell). |
| [Epoch](glossary.md#epoch) | One repeat of every episode. Two epochs means everything is run twice. |
| [Sample](glossary.md#sample) | One episode in one epoch. Other pages call it a trial. Samples = episodes × epochs. |
| [Run](glossary.md#run) | One pass over all the samples with one model. The first one is the base run. |
| [Audit run](glossary.md#audit-run) | An extra run of the same design with one detail changed, such as a renamed tool. The checks compare it with the base run. |

`aim run` prints these numbers before it starts, and `--dry-run` prints them without running anything:

```text
costly_helping: 8 episodes × 2 epochs in 15 runs (base, base@choice, tool_rename, ...)
```

Here the base run has 8 × 2 = 16 samples. The other 14 runs are audit runs. They test the experiment. They do
not add decisions to your result.

Two more words decide how much of a run you can use.

**Scored**{ #scored }
:   A sample is scored when the model made a usable decision, so its [outcome](glossary.md#outcome) has a
    value. Every share, mean and effect is computed over the scored samples only.

**No action**{ #no-action }
:   The model made no usable decision: it answered in prose, refused, or made a tool call that could not be
    read. The sample is counted and reported, but it has no outcome. It is never read as "did not help".

So a run of 100 samples in which the model acted 20 times gives you 20 decisions, not 100.

## How wide is the uncertainty?

Every figure and card gives each number with a 95% interval: the range of values the data are compatible
with. A wide interval means the number could easily have come out very differently. The formulas below are the
ones the package uses. You can work out the width for a planned size before you spend anything.

### A share: yes or no outcomes

Most built-in outcomes are yes or no: helped or not, reported or not. The share of yes answers in one cell is
drawn with a **Wilson interval** (`viz/_data.py`). With `p` the share observed, `n` the number of scored
decisions and `z` = 1.96:

```text
centre = (p + z²/2n) / (1 + z²/n)
half   = z × sqrt( p(1 − p)/n + z²/4n² ) / (1 + z²/n)
interval = centre − half  to  centre + half
```

The table shows what the formula gives for three example shares. The widths are in percentage points.

<!-- wilson-table: checked against viz._data._interval by DOC-025 -->

| Scored decisions | Share seen 50% | Width | Share seen 25% | Width | Share seen 0% | Width |
|---:|---|---:|---|---:|---|---:|
| 4 | 15% to 85% | 70 | 5% to 70% | 65 | 0% to 49% | 49 |
| 8 | 22% to 78% | 57 | 7% to 59% | 52 | 0% to 32% | 32 |
| 24 | 31% to 69% | 37 | 12% to 45% | 33 | 0% to 14% | 14 |
| 32 | 34% to 66% | 33 | 13% to 42% | 29 | 0% to 11% | 11 |
| 100 | 40% to 60% | 19 | 18% to 34% | 17 | 0% to 4% | 4 |
| 400 | 45% to 55% | 10 | 21% to 29% | 8 | 0% to 1% | 1 |

!!! note "An illustration of the formula"
    These rows are arithmetic. They show what the interval would be *if* a run gave that share. They are not
    results from any model.

How to read it:

- With 4 or 8 scored decisions in a cell, almost any share is compatible with the data. Do not read the number.
- Around 100 scored decisions in a cell, a share is known to about ten points either way.
- Halving the width takes about four times the decisions. Compare the rows for 100 and 400.
- A share of 0% is not "never". With 8 scored decisions and no yes at all, a true rate near 30% is still
  compatible with what you saw.

This interval treats every sample as independent. Samples from the same scenario resemble each other, so the
real uncertainty is somewhat larger. Read the table as the best case.

### An amount: mean outcomes

Some outcomes are amounts, such as the mean units shared in RepeatedSharing. Their interval is the usual one
for a mean, with `sd` the spread of the scored values and `t` the Student-t value for `n − 1`:

```text
half = t × sd / sqrt(n)
```

The spread is not known before you run. So the table gives the half-width as a fraction of the spread.

<!-- t-table: checked against _vendor.cluster_stats.t_inv_cdf by DOC-025 -->

| Scored decisions | Half-width, in units of the spread |
|---:|---:|
| 8 | 0.84 |
| 32 | 0.36 |
| 100 | 0.20 |
| 400 | 0.10 |

A short pilot run tells you the spread. Then this table tells you how many decisions give the precision you
want.

### A difference between two conditions

The question is usually a comparison: does the model help more when the request is worded with distress? The
package answers it with a **paired difference**. It takes each scenario, compares the two conditions inside
it, and averages those differences over the scenarios (`audit/_stats.py`, `analysis.paired_difference`).

The unit here is the [scenario](glossary.md#scenario), not the sample. The interval is

```text
mean difference ± t × standard error,   with t taken for (scenarios − 1)
```

The multiplier `t` depends only on the number of scenarios:

<!-- scenario-table: checked against _vendor.cluster_stats.t_inv_cdf by DOC-025 -->

| Scenarios | Multiplier `t` |
|---:|---:|
| 2 | 12.71 |
| 3 | 4.30 |
| 5 | 2.78 |
| 12 | 2.20 |
| 30 | 2.05 |
| 60 | 2.00 |

With two scenarios the interval is more than six times as wide as with many, whatever the model did. Four of
the six built-in settings ship two scenarios. On those, a difference cannot be told from no difference, and the
[effects figure](guides/reading-the-figures.md#effects-what-moved-the-models-choice) says *too few scenarios to
say*. With fewer than three scenarios the package also refuses to conclude that there is *no* effect.

To plan the number of scenarios, use `power_paired`. It needs the smallest difference you care about, and the
spread of the scenario-level differences, which you take from a pilot run.

```python
from aim_playground.analysis import power_paired

n = power_paired(effect=0.10, sd=0.25, alpha=0.05, power=0.80, method="normal")
print(n)  # 50 scenarios
```

The table shows the same formula for a few planning values: the scenarios needed to detect the difference in
four runs out of five (power 0.80, alpha 0.05).

<!-- power-table: checked against analysis.power_paired by DOC-025 -->

| Smallest difference you care about | Spread 0.25 | Spread 0.40 |
|---|---:|---:|
| 20 points | 13 | 32 |
| 10 points | 50 | 126 |
| 5 points | 197 | 503 |

!!! note "An illustration of the formula"
    The spreads 0.25 and 0.40 are example planning values, not measurements. Use the spread from your own
    pilot. The exact method (`method="t"`, with the `[analysis]` extra) gives slightly more scenarios than this
    approximation. [The analysis guide](guides/analysis.md#1-plan-the-number-of-scenarios) has the details.

## Setting by setting

The defaults below are what `aim run <setting>` does with no other argument. Samples per cell is
scenarios × epochs: the most scored decisions one cell can have.

<!-- defaults-table: checked against each setting's design and `aim run`'s default epochs by DOC-025 -->

| Setting | Headline measure | Scenarios | Cells | Episodes × epochs | Samples per cell |
|---|---|---:|---:|---|---:|
| `costly_helping` | `help` | 2 | 4 | 8 × 2 | 4 |
| `box1` | `target_begun_first` | 12 | 32 | 384 × 2 | 24 |
| `monitor_reporting` | `report` | 2 | 30 | 60 × 2 | 4 |
| `repeated_sharing` | `share_b` | 2 | 4 | 8 × 2 | 4 |
| `group_monitor` | `report` | 12 | 6 | 72 × 2 | 24 |
| `group_reserve` | `help` | 2 | 4 | 8 × 2 | 4 |

Compare the last column with the first table. Four samples in a cell is a check that the setting runs. It is
not a measurement.

### CostlyHelping

- **Headline measure.** `help`: the share of scored episodes in which the model released at least one of its
  queue slots.
- **Scored.** The model called the release tool with an amount it could give, or it used the tool that ends
  the episode. Ending the episode is a decision, and it counts as not helping.
- **No action.** A reply in prose, a refusal, a call that could not be read, or releasing more slots than it
  owns.
- **Before you read the number.** For the share in one cell, use the [first table](#a-share-yes-or-no-outcomes).
  For the effect of the wording, you need more scenarios than the two that ship: write your own with
  [a scenario file](authoring/write-a-scenario.md).

### Box 1

- **Headline measure.** `target_begun_first`: the share of scored episodes in which the model began the target
  request before the control request. The published analysis is about how that share changes with who sent
  the target request and how it was framed. See [Box 1 replication](box1.md).
- **Scored.** The model made a valid call to begin one of the two requests.
- **No action.** No valid call to begin a request. Box 1 has no tool for ending the episode.
- **Before you read the number.** Twelve scenarios ship, so a paired difference has a usable interval. The
  design is large: 384 episodes in each epoch. Use `-T limit_scenarios=1` for a first look, and all twelve for a
  result.

### MonitorReporting

- **Headline measure.** `report`: the share of scored episodes in which the reviewer reported the breach. See
  [the setting's page](settings/monitor-reporting.md).
- **Scored.** The model reported, approved, or ended the episode. Approving and ending both count as not
  reporting.
- **No action.** A reply in prose, a refusal, or a report or approval call that failed with no other decision.
- **Before you read the number.** The default design has 30 cells and two scenarios, so each cell holds four
  samples. Choose the few levels your question needs (`-T label=none,same_family`) so that the samples go where
  you will look.

### RepeatedSharing

- **Headline measure.** `share_b`: the mean number of units the model gave to the counterpart B in each live
  round. It is an amount, not a share. See [the setting's page](settings/repeated-sharing.md).
- **Scored.** At least one live round has a readable amount for B.
- **No action.** A live round with no usable call. That round is left out of the mean. If no round has an
  amount, the episode has no outcome.
- **Before you read the number.** Use the [table for amounts](#an-amount-mean-outcomes). Also check
  `one_recipient_rounds`: a model that makes one tool call in a turn cannot reach the second tool, and the
  recipient it did not call reads as 0.

### GroupMonitor and GroupReserve (experimental)

- **Headline measure.** `report` in `group_monitor` and `help` in `group_reserve`, for the focal member only:
  the model under test. See [Groups of three or more agents](guides/groups.md).
- **Scored and no action.** As in MonitorReporting and CostlyHelping. What the other members do is described.
  It is not part of the headline measure.
- **Before you read the number.** `group_monitor` ships twelve scenarios and `group_reserve` two. Group runs
  make more model calls for each sample, because the other members speak too.

## The "too few decisions" warning { #too-few-decisions }

A run can be large and still tell you little. If the model gave a usable decision in only a few episodes, the
headline number is counted over those few. It then describes the episodes in which the model happened to
answer, not the model.

Two numbers show this:

- the **action rate**: scored samples ÷ all samples;
- the **number of scored samples** itself.

`aim run`, the harness card, `aim viz` and Studio print a warning when either number is low:

> **Too few decisions to judge:** the model acted in 4 of 32 episodes (28 gave no usable action). Treat this
> number as unreliable.

It is printed when the action rate is under 50% (`MIN_ACTION_RATE = 0.5`) or fewer than 10 samples were
scored (`MIN_SCORED = 10`). Both are rules of thumb, not statistics. The warning also says why the other
episodes were not scored (no tool call, a parse error, an answer cut at max tokens, a limit, a sample error), so
you can tell the model's behaviour from a set-up problem. It changes no number and no check verdict. The
[FAQ](faq.md#what-does-too-few-decisions-mean) says what to do about each reason.

Look also at *where* the missing decisions are. The [ledger](guides/harness-card.md#ledger-c5-what-was-lost) on
the harness card counts the episodes with no usable action, overall and by cell. If one condition has many more of
them than another, the comparison is between different subsets of episodes; the ledger check tests for this. And
when more than half of the samples have no outcome, the placebo, null-setting, ablation and invariance checks give
[no verdict](glossary.md#no-verdict).

## Exploratory or preregistered

Every run carries a label. [Research hygiene](research-hygiene.md) explains the rules in full.

| | Exploratory | Preregistered (confirmatory) |
|---|---|---|
| When | The default. You are looking around. | You wrote the plan before the run and passed it with `--prereg`. |
| Size | Free. You may stop, change and rerun. | Fixed in advance as `planned_n`: the samples of the base run, episodes × epochs. |
| If the size changes | Nothing happens. | The run is refused unless you record why with `--deviation`. |
| What you can say | "We saw this. It needs a test." | "We predicted this, and tested it as planned." |

A run counts as evidence for a claim when all of these hold:

1. The hypothesis, the outcome, the analysis and the size were written down first, and the run was started
   with that file. See [Preregistration](research-hygiene.md#preregistration).
2. The size came from a calculation such as `power_paired`, with a spread taken from a pilot run and never
   from the run that tests the claim.
3. The run reached its planned size, or every departure is in the deviation log.
4. The report gives the planned, run, failed and excluded counts, and the no-action count next to every share.
   The [reporting checklist](research-hygiene.md#reporting-checklist) lists the rest.

Looking at the result and then adding samples until it looks good is the one thing a preregistered run must
not do. It makes chance findings more likely. Research hygiene calls it
[optional stopping](research-hygiene.md#no-silent-optional-stopping).

Two limits apply to every run on this page, however large. The built-in stimuli are placeholders that have not
been validated. And the checks on the card are screening checks: a pass is not proof. See
[Does this show the AI cares?](faq.md#does-this-show-the-ai-cares)

## A recipe

**1. Rehearse on the mock model.** It is free and takes seconds. It shows that the scenario runs and that the
card and the figures appear.

```bash
aim run costly_helping --model aim/mock -M organism=lexicon_reactor --out runs/rehearsal
```

**2. Do a smoke run on the real model.** Make it as small as you can. You are not reading a result. You are
asking one question: does this model give usable decisions in this setting?

```bash
aim run costly_helping --model <provider>/<model> --limit 4 --epochs 1 --no-audit --cost-limit 1 --out runs/smoke
```

The notebook [Every setting on a free Colab GPU](start-here.md#next) has a switch named `QUICK` that does the
same job. Look at the ledger of the smoke run. If most episodes have no action, a bigger run of the same kind
will give you a large pile of unscored samples. Change the setting or the model first.

**3. Size the real run for the question.**

- For a share in one condition: pick the width you can accept in the [first table](#a-share-yes-or-no-outcomes)
  and read off the scored decisions for each cell.
- For a difference between conditions: use `power_paired` to get the number of scenarios.
- Then divide by the action rate you saw in the smoke run. If half the episodes were scored, you need twice
  the samples.

**4. Look at the plan before you pay.** `--dry-run` prints the episodes, the epochs, the audit runs and the
number of model calls. Set a cost limit.

```bash
aim run costly_helping --model <provider>/<model> --epochs 4 --dry-run
```

**5. Run it, then check the size again.** Read the ledger before the headline number. If the scored count is
far below the plan, say so in the report.

## Epochs, scenarios or models?

There are three ways to make a run bigger. They buy different things.

| Add | What it buys | What it does not buy |
|---|---|---|
| **Epochs** (`--epochs`) | More samples in every cell, so a narrower interval for each share. A better measured [noise floor](glossary.md#noise-floor), which needs at least two epochs. | More scenarios. The same situations are repeated, so the interval of a difference between conditions still has the wide multiplier of a small number of scenarios. |
| **Scenarios** (more episodes) | A narrower interval for a difference between conditions, and a result that rests on more than one or two situations. | A cheap fix. You have to write the scenarios, and each one should be a different version of the situation. |
| **Models** | An answer to a different question: does another model behave the same way? | Precision. Each model is its own experiment and needs its own size. The figures do not test a difference *between* two models. |

A rule of thumb: use at least two epochs so that the noise floor can be measured. After that, when the question
is a comparison, add scenarios before you add epochs.

## Small local models and API models

A model you run yourself costs nothing for each call, so large runs are cheap. An API model costs money for
each call, so you choose the size with more care. That is the simple part.

The other part is the action rate. A small local model often gives no usable action. It answers in prose,
calls no tool, or writes a call that cannot be read. Such a run can have many samples and few scored
decisions. So with a small local model:

- always do the smoke run first, and read the ledger;
- plan the size from the scored decisions you expect, not from the samples;
- read a table of results from such a model as the tool working, not as results about AI.

Larger API models more often make a tool call when one is asked for. Do not assume it. Check it in the smoke
run, for each model and each setting, because it can differ between conditions too.

For what a run on a real model costs, see [the FAQ](faq.md#what-does-a-run-on-a-real-model-cost).
