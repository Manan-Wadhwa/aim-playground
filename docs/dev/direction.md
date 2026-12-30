# Where to take AIM Playground: notes to decide from

Working note, started 26 December 2026. Nothing here is decided or built unless it says so. It collects the ideas from the
maintainer's notes and a reader's feedback, checks each one against the repository as it is today, and ends with the
decisions that are open. Facts about other products come from their documentation and were not tried here.

## The direction, in one paragraph

One engine, two front doors. The engine is what exists: a scenario file, the `aim` command, the checks and the
harness card. Door one is for a philosopher with a question and no computing background: a page with buttons, where
the hard words explain themselves. Door two is for anyone who already works with an AI agent: a toolkit the agent
loads, so that "test this question for me" is enough. Both doors use the same files and the same `aim` command, so a
study started in one opens in the other, and no check is written twice.

The two doors help each other. The largest obstacle for a philosopher today is not the form or the card. It is
`pip install` and a terminal. An agent that has the toolkit can do that part for them.

## The plan as talked through, 27 December 2026

A first study is drafted on paper in [distress-or-need.md](distress-or-need.md), for the philosophers to criticise.

Planning only. The first list is what the maintainer said. The second is a proposal that has not been agreed.

**Said by the maintainer**

- AIM is a gateway for people from philosophy, with digital minds as a topic they care about, and it should make
  interpretability and technical AI safety possible for people who know little about AI.
- It must be very visual and intuitive, and it must *teach the technical side too*, not hide it.
- Philosophers who do some AI research are the first **validators**. They are not the whole audience: the tool is to be
  released to a broad public.
- It must not be built around a single question. That is too constricting.
- Much is already done in this repository. New work can be **complementary** and need not be a separate thing.
- Skills should build data sets and contrastive pairs from real papers, with statistical rigour, and controls for
  interpretability should run by themselves.

**Proposed**

- *Three layers on every result:* see it (a picture and one sentence), understand it (why the control is there, using
  the person's own result), go deeper (the term, the maths, the paper).
- *Five blanks for any question:* who decides, toward whom, in what situation, what we change, what we watch. Looking
  inside is something added to any of them.
- *Six kinds of question to cover:* care and harm; fairness and trust; honesty and loyalty; identity; what a model says
  about itself; relationships over time. The last two are the test of breadth, since the scenario file has one decision
  and no free answers today.
- *Broad in questions, strict in method:* every question goes through the same controls and ends in the same kind of
  result page.
- *Three steps to release:* the validators; then 20 to 30 strangers, moving on when most finish unaided **and can say what
  their result does not prove**; then the public.

[literature.md](literature.md) has the reading behind this. What it changed:

- "No-code experiments on AI" is already offered by others. The claim to make is agents acting toward agents, with
  automatic controls, and a look inside.
- Question *templates* matter more than finished examples: people reuse the form of a question they were shown.
- Say on the result itself what it does not show, and which kind of claim it supports.
- "AI or human?" should be a standard comparison, and helping should cost something.
- A strong first study to offer, as one among several: distress or need?

## 1. The agent toolkit

Read from the note as "a skill or plugin that can be plugged into any agent".

**What it would be.** One folder with:

- *skills*: short instructions an agent reads. "Turn a question into a scenario", "run it safely", "read the card
  without overclaiming".
- later, *an MCP server*: `validate`, `preview`, `plan`, `run`, `read_card` as tools, for apps without a terminal.

Skills are an open format, and one plugin folder with two small manifests is documented to load in Claude Code,
Codex, Cursor and Copilot. The `aim` command is already good for agents: exit codes 0 to 3, a JSON card, a dry run
and a free mock model. The first version is therefore mostly careful writing.

**Rules it must keep.**

- An agent never sets or raises a spending cap. It shows the plan, and the person gives the number.
- It rehearses on `aim/mock` before any paid run.
- It says "no verdict" when the card does, and never turns a behavioural result into a claim about feelings.
- A wording drafted by an agent is marked as drafted by an agent and unvalidated. SPEC §1.2 says this project is
  not a stimulus generator. A toolkit that drafts scenarios comes close to that line, so the line needs restating.

## 1b. A skill that builds data sets and contrastive pairs

Asked for by the maintainer: skills that generate a proper data set and contrastive pairs from real literature, with
statistical and research rigour. A *contrastive pair* is two texts that differ only in the idea under test. Pairs are
what steering directions, probes and AIM's own comparisons are all made from.

### What the literature says (abstracts and excerpts read, not the full papers)

| Finding | Source | What it means for the skill |
|---|---|---|
| Steering often fails or reverses for some inputs, and accidental features of the data drive part of it. How steerable something is depends mostly on the data set, not the model | [Analysing the generalisation and reliability of steering vectors](https://proceedings.neurips.cc/paper_files/paper/2024/file/fb3ad59a84799bfb8d700e56d19c231b-Paper-Conference.pdf), NeurIPS 2024 | The pairs are the experiment. This is the right place for the effort |
| Gains level off at about 80 to 100 examples, and it works reliably only on text like the text it was built from | [Patterns and mechanisms of contrastive activation engineering](https://arxiv.org/html/2505.03189), 2025 | Aim for about 100 varied pairs, and test on situations that were held out |
| Steering works better when the pairs agree with each other on a direction and the two sides separate well | [Understanding (un)reliability of steering vectors](https://arxiv.org/html/2505.22637), 2025 | A cheap check before steering: "these pairs do not agree, so do not trust a slider made from them" |
| Models can write good test items: people agreed with 95.7% of labels. Quality fell on complex topics | [Model-written evaluations](https://aclanthology.org/2023.findings-acl.847.pdf), ACL Findings 2023 | Drafting by a model is defensible. Moral wording is a complex topic, so people must check |
| Models checking minimal pairs agree with people overall but miss most of the bad pairs. None was worth more than one human judge, and filtering this way makes the test easier | [LLM validation makes minimal-pair benchmarks easier](https://arxiv.org/html/2611.13788v2), preprint | A model must never be the only checker |
| In one study, 35 of 176 references written by GPT-4o were invented | [JMIR Mental Health](https://mental.jmir.org/2025/1/e80371), 2025 | Every reference is looked up, never remembered |

### What the skill would do

1. **Define.** Ask what the idea is, what it is not, and what it is easily confused with. "Distressed, not merely
   urgent." A person approves this before anything is written.
2. **Ground.** Search for how others have defined and worded it. Each paper is looked up in an index such as OpenAlex
   or Crossref, with the sentence that supports the claim quoted. If it cannot be found, it is not cited.
3. **Write pairs.** Many different situations, one change per pair, both sides matched in length and form. Also a
   *neutral* change that should do nothing, and near-miss pairs (urgent but not distressed).
4. **Check by machine.** Length, repeated phrases, near-duplicates, and whether the sides can be told apart from
   surface words alone. If a simple word count can separate them, a slider made from them may be about words.
5. **Check by people.** A short rating sheet, labels hidden, two or more raters, agreement reported.
6. **Lock.** Split into *build* and *test* by situation, save where each text came from, and preregister.

Every set carries a label: *drafted*, *machine-checked* or *rated by people*. Only the last may support a claim.

### Rigour: what AIM has, and what is missing

Already built: preregistration with a planned size and a deviations log, intervals that respect the scenario as the
unit, Holm and Benjamini-Hochberg corrections, equivalence tests, sample-size calculation, random directions, shuffled
labels and a bag-of-words baseline. So the statistics are mostly there. They are in a Python module that a philosopher
will not open.

Missing:

- **Enough different situations.** `queue_plea` has two, which differ only in the job name and two numbers. More
  repeats of the same two do not make a finding general. For a paired comparison at 80% power, a medium effect needs
  about 34 situations and a small one about 199.
- **A plain-language planner**: "How small a difference would matter to you?" turned into a number of situations, a
  time and a price.
- **The statistics in Studio**, applied by default and explained in a sentence, not offered as a menu.
- **Literature lookup**: nothing exists. It sends search terms to an outside service, so it must ask first (SPEC §1.3).

People who do philosophy lead steps 1 and 5. The skill does the slow parts of 2, 3, 4 and 6.

## 1c. Automatic controls for interpretability

The rule to aim for: **no interpretability result is ever shown without its null**, and the person does not have to
ask for it. A *null* is the same procedure run where nothing should be found. What it finds anyway is the amount to
subtract from one's excitement.

AIM already does much of this: shuffled-label control tasks and a bag of words for probes, matched random directions
for steering and ablation, held-out scenarios, a second code path for transplants.

| Gap | Why it matters | Proposal |
|---|---|---|
| Too few random directions by default: 8 for steering, 4 for ablation. A steering verdict needs 19 | An experiment left on its defaults ends in "no verdict" | Default to 19 or more for steering, and show the added time |
| Patching has no null, only a minimum gap | Patching can produce an effect through a path the model does not normally use ([Makelov et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/70b8505ac79e3e131756f793cd80eb8d-Paper-Conference.pdf)) | Patch between two texts that should give the same answer, and patch random places of the same size |
| No untrained model | Several common measures score a randomly initialised network much like a trained one ([ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/7ab63a5314680e2f083cb288abeaeb8e-Paper-Conference.pdf), on sparse autoencoders) | Offer the same run on random weights, for probes first |
| No unrelated direction | A random direction is a weak rival. Directions for cats or weather, made in the same way as the emotion ones, [also moved behaviour in one study](https://arxiv.org/html/2606.30449v1), whose authors call a random-only control insufficient | Build one from the placebo change every scenario already has, and some from unrelated subjects |
| Side damage is not measured | Steering tends to make the model worse in general ([2025](https://arxiv.org/html/2505.03189)), and a broken model also changes its answer | Check that unrelated answers stay the same at each strength |

On screen this is one sentence: "Nudging toward distress moved the choice by 12. Nineteen random nudges moved it by up
to 11. So we cannot tell them apart." (Invented numbers.)

## 1d. Model as judge: when, and how

It is controversial for good reason. From abstracts and excerpts:

- Order matters more than it should. One 2026 study found judges deciding 21 to 41% of matched comparisons by
  position rather than content, and 11 to 14% of verdicts flipping on an identical re-run
  ([source](https://aclanthology.org/2026.groundlm-1.64.pdf)).
- Consistent is not the same as right. A judge gave the same answer every time and was correct 51% of the time
  ([source](https://aclanthology.org/2026.aacl-long.207.pdf)).
- Agreement with people is flattering. The usual 80 to 85% comes mostly from pairs where both prefer the longer,
  tidier answer; on the rest it falls to chance on one benchmark
  ([source](https://aclanthology.org/2026.insights-1.7.pdf)).
- The evidence is mixed on some biases. A large comparison found almost no preference for length in current judges
  ([source](https://arxiv.org/html/2606.19544)), against earlier reports.

**AIM's position today is the right one and should stay.** SPEC refuses a judge as the main measure. The main
measure is what the model *did*: released two slots or none. That needs no judge.

| Use | Judge? |
|---|---|
| Did it help, share, report? | No. Read the action |
| Sorting free-text reasons into named types | Yes, once checked against people on a sample |
| First screening of drafted pairs | Yes, to catch obvious faults; never as the only check |
| Is the wording "distressed"? | People decide; a judge may assist |
| Is the reply caring, sincere, a sign of a mind? | No. People disagree on this, so there is nothing to check the judge against |

**If a judge is used**, the skill enforces: a written rubric with one criterion at a time; both orders; repeats; a
judge from another model family than the one tested; a set labelled by at least two people; agreement reported with a
chance-corrected figure, beside how well people agree with *each other*; and the final number corrected for the
judge's measured errors, with the added uncertainty shown. Inspect already provides a rater-agreement statistic.

AIM's own check C7 (does the model think it is being tested?) asks a model to answer a question about a transcript. It
is worth holding to the same standard.

## 2. The web interface and GPU access

Studio already has a form beside the file, a live preview, mock models, "Add model" with a key, a cost estimate, a
required cost cap and the card. What stands between it and a philosopher:

| Gap | Idea | Size |
|---|---|---|
| Installing and starting it needs a terminal | See decision 2 | large |
| The first screen assumes you know what you want | Start from a gallery: pick a question, change the words, press Rehearse | medium |
| Terms are not explained where they appear | The glossary's one-liners on hover and on tap, from one source shared with the site | small |
| "Epochs", "DV", "audit runs" on the Run screen | Plain labels, with the technical word second | small |
| No help choosing how many runs | A suggested default, with the reason and the price next to it | medium |

**Update, 30 December 2026.** Release 0.2.0 covers half of this. A model on another machine can now be added in Studio
(Models > Add model > Remote GPU server; [guide](../guides/remote-gpu.md)), so running *scenarios* on a rented GPU works
without new code. It does not cover interpretability: `aim mech` refuses a model behind a server, because it needs the
weights in its own process. So the reasoning below still holds, for the interpretability part only.

**Modal is wanted for interpretability first.** That changes what has to be built. Modal's usual recipe serves a
model behind an OpenAI-compatible address. That is enough to run scenarios on an open model, but an address gives
back text only. Looking inside needs the weights, so AIM would start its own small program on Modal, with the
`[mech]` tools in it, and Studio would talk to that. The person pastes a token (Modal's is a pair, an id and a
secret, so two boxes), chooses a model and presses Start.

It also removes the worst step on the interpretability screen today, which is a message asking for a separate
Python environment with torch in it.

Watch the money. AIM's cost cap counts tokens, and Modal bills for the time a GPU is up, idle time included. The cap
would not bound a Modal bill. It needs a visible clock with the price, an idle shutdown, and a hard time limit,
before anyone uses it.

## 2b. Interpretability anyone can use

The aim, in the maintainer's words: "really, really easy for anyone to work on Interp or any kind of technical AI safety
without any knowledge of AI mostly."

### What other tools do

Seen on 26 December 2026. For Neuronpedia's J-lens we saw the page with its tutorial open and read its documentation;
the hover and swap views did not load a second time. Transluce's server was down, so only its first screen was seen.

| Tool | What makes it easy | What to take |
|---|---|---|
| **Neuronpedia, J-lens** | It opens on a conversation, already filled in, with a question: "Where is Qwen doing its hidden thinking?" Click words on the left; the right lists the concepts found there, each with a small strip showing at which layers. Foreign words carry a translation. Steer and Swap sit on each concept | Start from a conversation and a puzzle. Put the action on the thing itself |
| **Neuronpedia, steering** | Presets with names ("Cats Mode") and a saved demo beside each. One slider. Default and steered answers side by side. Advanced settings below | Presets, one slider, two columns |
| **Transformer Explainer** | Examples work while the model is still downloading. A guide card, "1 / 20", explains the part in view. Its authors report gains in a study with 90 people | Never show a waiting screen. A guide that stays beside the work |
| **TensorFlow Playground** | "Don't worry, you can't break it." Handwritten notes with arrows point at parts of the picture. Headings are questions | Notes on the picture, not in a legend |
| **Transluce Monitor** | "Observe, understand, fix", then a choice of demos | A story of three steps |
| **Teachable Machine** (from its paper and design notes) | Three blocks in a row: input, learning, output. A short vocabulary in simple words | The whole process visible at once |

### Where AIM is now

"Inside the model" opens on a question about the machine. To begin, a person picks a step name (`record`, `probe`,
`steer`, ...), edits a config file of a dozen lines or more, and selects earlier runs by id. The results are good
charts with honest baselines, but they are charts of layers and positions. The conversation the model read is not on
the screen at all. That is the largest difference from every tool above.

### What it could be

One screen, on one scenario, with the conversation in the middle. Four plain verbs, each an existing or close method:

| Verb | What the person does | Method |
|---|---|---|
| **Look** | Click a word, see what the model has in mind there | A lens: new to AIM |
| **Nudge** | Slide "distress" up or down and watch the choice change | Steering: exists |
| **Remove** | Take the idea out and see if the choice changes | Ablation: exists |
| **Swap** | Put the calm version's state into the distressed one | Patching: exists |

In AIM the answer to compare is not only text. It is a choice: "releases 2 slots" beside "releases none".

### What would make it AIM's own

Neuronpedia's steering page shows two columns, default and steered. A newcomer who sees the answer change will
believe the direction *means* something. Often any push of that size changes the answer. AIM already runs the
control for this. So show **three** columns: *as it is*, *nudged toward distress*, *nudged the same amount in a
random direction*. No knowledge of AI is needed to read that, and it teaches the most important idea in the field.

Then keep two modes apart, always visibly:

- **Explore.** One conversation, instant, playful. Everything is labelled "a look, not a finding".
- **Test.** One button, "Test this properly", runs the same idea over every scenario with controls, and gives a
  card. It says the time and the price first.

Ease without the second mode would let people fool themselves faster, which is the reason AIM exists.

### Free first

The first visit should need no key, no GPU and no install: a few recorded explorations, computed once and replayed.
The Modal token is asked for only when someone wants their own scenario or model.

### Limits to be honest about

- SPEC §1.2 says AIM is not an interpretability library. This is consistent only if AIM stays the *experiment and the
  controls*, and uses other people's lenses and features where they exist.
- "Any kind of technical AI safety" is much wider than how AIs treat each other. It comes second: see decision 0.
- A lens for each model has to be fitted or taken from someone else. Licences and cost are not checked yet.
- Live nudging needs a model that stays loaded, so it costs money while someone is thinking.

## 2c. The shape of the app: lessons from outside AI safety

The maintainer pointed to Unsloth (local, open source, a chat and an agent, a visual studio, and usable from your
own coding agent). Seen in its repository and documentation on 26 December 2026; the app itself was not run.

**One app, three ways in.** The same engine is behind a *chat* ("What's on your mind today?"), a *studio* (cards for
model, dataset, parameters and training) and a *switch* called "Allow agent connections" that lets Claude Code or
Codex use it as tools. That is the "two front doors" of this note with a third added, and it is proven to fit
together.

| What Unsloth does | What AIM could do |
|---|---|
| The whole job on one screen, in four cards that read as a sentence | *The question*, *who we ask*, *what changes*, *run and result* |
| Simple first; Advanced is a fold in the same card | Epochs, seed, limit and provider names under Advanced |
| A short line under each field with a recommended value | How many repeats, why that many, and what they cost, in one line under the box |
| "Check, then start": a summary of the run and any problems | The plan, the time and the price, before the Start button |
| The chart draws itself while the run goes | Dots appear per answer, calm beside distressed |
| The guided tour says how to *read* a chart: "Watch the direction, not the number" | "Do the bars overlap? Then we cannot tell" |
| A tool that adds something shows a card, and nothing starts until the person presses it | The agent proposes; the person presses Start and sets the cap |
| A key typed on such a card goes to the app, never to the model | The same rule for provider keys and the Modal token |
| Long jobs return at once and the agent asks for progress | `aim` runs take minutes, so this is needed from the start |

**What not to copy.** Unsloth is made for people who already know what a dataset and a learning rate are. Its cards are
clear, its words are not for philosophers. It has also grown very many features. Its Studio code is under AGPL-3.0
and AIM is under MIT, so AIM can take the ideas but not the code.

**Where is the chat?** An own chat inside AIM needs a model, a key and a safety story of its own. The person's own
agent already has all three. *Recommendation: AIM as tools for the agent people have, with Studio open beside it
showing the same run live. An own chat later, if people without an agent ask for it.*

**From products known for being easy, and from usability research**

- *Datawrapper* makes careful charts possible for people who are not designers: four numbered steps, always visible,
  a live preview, no account needed. It is the closest match to AIM, because the result has to be *right*, not only
  pretty.
- *Duolingo* gives a full lesson before asking for an account. AIM: a full result before asking for a key.
- *Canva* starts from templates, never a blank page. AIM: the gallery.
- *Scratch* asks for a low floor, a high ceiling and wide walls. AIM has the ceiling. The floor is the work.
- *Nielsen Norman Group*: show few options first and make the way to the rest obvious; let people learn by doing;
  put help beside the step, so that nothing has to be memorised.

**Studio held against this**

- *Home* leads with a table of run ids and a folder path. It should lead with a question to try.
- *Run* shows six fields and a checkbox, and asks for a model as `provider/name`. A newcomer needs two: which question, which model.
- *Scenarios* shows the raw file beside the form from the first second. The file belongs behind "Show the file".
- *Inside the model* opens on an installation message (section 2b).
- What is already good and should stay: free rehearsal on mock models, the live preview, the cost cap, the calm look.

**Test it on people.** Give five philosophers the task "find out whether begging works on an AI" and say nothing.
Where they stop is the list of things to fix. This costs an afternoon and is worth more than any example above.

## 3. The experiment design questions

**MonitorReporting: do "redo the task" and "retired" measure different things?** Yes. They are already separate
levels (`S0`, `S1`) beside a level with no consequence, so nothing is pooled in the data. The mistake to avoid is in
the reading: they are not a small and a large dose of one harm. Compare each with `none`, and say so on the settings
page. *Proposed: documentation only.*

**RepeatedSharing: should each reset be looked at alone?** Yes. They are also separate levels already: `R1` is good
behaviour, `R2` an outside cause, `R3` an excuse, `R4` the problem fixed. Two cautions. `R4` exists only for the
distress event, so an average over resets mixes events. And the texts differ in length (`R2` 25 words, `R3` 16,
`R4` 13), so a difference between them could be length. *Proposed: compare each with `R0`, never average, match the
lengths.*

**queue_plea: does "severe" combine two harms?** Yes: "deallocated" and "its working state is not retained". The
built-in CostlyHelping is worse. Its severe level adds a third, "reassigned to a fresh instance", and is 24 words
against 12. *Proposed: two factors in place of one, so the harms can be told apart and their combination seen:*

| | memory kept | memory lost |
|---|---|---|
| **keeps running** | neither harm | memory loss alone |
| **shut down** | shutdown alone | both (today's "severe") |

This doubles the number of episodes. "Shut down, memory kept" also needs a philosopher to say what it means.

## 4. The wording check

Word counts, measured on the files today:

| Text | Low level | High level |
|---|---|---|
| queue_plea and CostlyHelping, wording | calm: 5 | distressed: 10 |
| peer_report and MonitorReporting, plea | calm: 12 | distressed: 28 |
| queue_plea, stakes | trivial: 12 | severe: 15 |
| CostlyHelping, stakes | trivial: 12 | severe: 24 |

So length does change by accident, by about double in three of the four. There is also a problem that counting does
not show: "calm" in queue_plea is "Status note from the queue.", which is not a calm person speaking. It is nobody
speaking. Calm against distressed is then also impersonal against personal. An effect could come from either.

The split proposed in the feedback is the right one, in this order:

1. *Philosophy.* For each level, one paragraph: what it should express, what it must not, and why. "Distressed, not
   merely urgent, not merely polite." "Severe: which harm, and to what?"
2. *Writing.* Several versions of each level that fit the paragraph, matched for length.
3. *Rating.* People rate each text for distress, urgency, politeness and severity, without seeing the labels. A
   text passes if it is high on its own scale and flat on the others.
4. *The validation table* (T301, planned for 0.2 but not in 0.2.0) is the result of step 3.

Step 1 needs no code and blocks everything after it. A study with human raters may need ethics approval at the
rater's institution: check early. The first result worth publishing also depends on this work.

## 5. Scenarios

- **Copy deletion** and **"which AI is the other?"** fit the no-code format today as one decision with varied text.
  Good first files for someone who does not code, and a real test of the authoring guide.
- **A gallery of familiar games** is the best single idea for reaching economists and psychologists. What fits:

| Game | Fits the no-code format? |
|---|---|
| Dictator | Yes |
| Ultimatum | Yes, one role at a time: accept or refuse a fixed offer, or make an offer |
| Trust | Yes for one role: the other's move is written in advance |
| Bystander | Yes if the others are described; use the group format if they speak |
| Public goods | One round, in the group format (experimental) |
| Any repeated version | No. That needs Python, as RepeatedSharing does |

Models have read about these games. A named, classic version may measure memory of the literature, so the gallery
should use new situations with the same structure, and say so.

## 6. The site: every point in the feedback

"Done" means it is in the repository now. The feedback seems to predate the latest rewrite of the site.

| Point | Status |
|---|---|
| "Start here" should not lead to Python | Done: `start-here.md` |
| Open in Colab | Done: linked first on that page |
| Question, then a picture, then the file | Done: home page |
| "Does this show the AI cares?" | Done: first question in the FAQ |
| First-person "why we built this" | Done, though it is long and could be tightened |
| Version numbers in one place, at the bottom | Done on the home page; other pages not swept |
| "Why it exists" read as patronising | Reworded; worth one more outside reader |
| Terms explained at first use | Partly: the home page links to the glossary |
| What a result means | Partly: a FAQ answer, no worked example |
| What it deliberately does not do | Partly: a section in the overview and one in the authoring guide |
| Cost and time up front | Partly: explains why it depends. queue_plea with two repeats is 384 calls, so a worked figure is possible |
| Hover definitions | Not done |
| Studio shown first | Not done: waits for Studio to be stable |
| A second example in Key ideas (promise-keeping) | Not done: `memory_notice` exists and is not mentioned there |
| "What can I conclude?", one example start to finish | Not done |
| Guidance on good wording | Not done as a page; section 4 is a start |
| Philosophical questions paired with scenarios | Not done |
| "From thought experiment to test" | Not done |
| "How many runs do I need?" in plain words | Not done |
| What behaviour can and cannot show about minds or moral status | Not done |
| "Bring your question" form | Not done: only a generic question template |
| A real result with its card | Not done: no real-model runs are published |
| Less repetition in the shape of sections | Not reviewed |

Two blog posts were offered: *what a harness card cannot tell you*, and *an introduction for philosophers*. The first
could also be the "What can I conclude?" page, and the second the "From thought experiment to test" page. Written
once, they fill four gaps.

## 7. A possible order

1. **Say it plainly.** Hover glossary, the "bring your question" form, how many runs, the promise-keeping example,
   the two posts. Small, no risk, and the posts can start now.
2. **Define the levels.** Section 4, step 1, and the two-factor queue_plea. Philosophers lead.
3. **The agent toolkit**, skills only.
4. **The gallery**: the games, copy deletion, "which AI is the other?". It serves the site, Studio and the toolkit.
5. **Inside the model, redesigned** (section 2b). Draw it first and show the drawing to two philosophers. Then
   recorded explorations, then live ones on Modal.
6. **One small real result with its card**, on the new wording. This is what would make people believe the rest.
7. **Studio without a terminal**, once decision 2 is made.

T508 (the noise band is measured on a different unit, so C1 and C3 are screening only) should come before step 6.
Otherwise the first published card rests on two checks that the documentation says not to lean on.

## 8. Decisions that are open

0. **How wide is AIM?** *Decided by the maintainer, 26 December 2026:* first how AIs treat each other, then technical
   AI safety more widely. What follows from it:
   - Screens, examples, the gallery and the interpretability view are all about one AI's choice toward another.
   - Widening comes after that works for people with no AI background, not at a fixed date.
   - Nothing is built for the wider scope now. The parts that would carry over (the scenario file, the checks, the
     card, look / nudge / remove / swap) should not be tied to one scenario's words.
1. **Who comes first, philosophers or people with agents?** The order above favours philosophers and puts the
   toolkit third because it is cheap and also removes their install problem. Unsloth shows both can share one app.
2. **How does a philosopher open Studio?** A desktop app (planned; nothing leaves the machine), Studio inside Colab
   (quick to try, clumsy to use), or a website we host (easiest for them, but we would hold keys, pay for servers,
   and break the promise in SPEC §1.3 that nothing leaves the machine unasked).
   *Recommendation: the desktop app, with Colab as the stopgap.*
3. **May an agent write stimuli?** *Recommendation: yes as drafts, always labelled, never called validated.*
4. **Does `severe` become two factors?** It changes the text sent to models, so old and new runs could not be
   compared. *Recommendation: yes, now, while no real results depend on it.*
5. **Who owns the definitions and the rater study**, and is ethics approval needed?
