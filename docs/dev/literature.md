# Literature notes

Reading for the direction in [direction.md](direction.md). Started 27 December 2026.

How to use this page: each entry says what was found and what it means for AIM. **Unless an entry says otherwise, only
the abstract and excerpts were read, not the whole paper.** Read the paper before citing it in public or building on a
number. Entries marked *secondary* come from someone else's summary.

## The short version

1. **"No-code experiments on AI" is taken.** Several tools do it. What none of the pages read describe is agents acting
   toward agents, with automatic controls, and a look inside. That is the claim to make.
2. **The field's headline effects are fragile.** They shift with the label, the wording, the price of helping, and
   whether the other party is an AI at all. AIM's job is telling these apart.
3. **There is a clean first study waiting:** does a model respond to an agent's distress, or to its need? (Section 1)
4. **People get stuck on the interface, not the ideas,** and leave overconfident. So limits belong on the result itself,
   and question templates matter more than explanations. (Section 5)
5. **Philosophers already have criteria that match AIM's tools one for one.** (Section 8)
6. **Every result should state what kind of claim it supports.** (Section 8)
7. **Random directions alone are too weak a control for steering.** Unrelated subjects can move behaviour too. (Section 6)

## 1. How AIs treat other AIs

| Source | What it reports | For AIM |
|---|---|---|
| [Welfare Regard in Multi-Agent Systems](https://arxiv.org/html/2611.10017v1), 2026 (longer parts read) | Five models, seven environments. The authors say they have no strong evidence that concern for welfare *causes* the behaviour; it might be a general dislike of distressed text. See the box below on their distress result | The nearest neighbour, already cited in SPEC |
| [Peer-Preservation in Frontier Models](https://arxiv.org/html/2604.19784), 2026 (longer excerpts read) | Models told of past work with a peer inflate its scores, disable its shutdown or copy its weights. The authors list role-play and a general aversion to harm as rival explanations they did not separate | Already a pattern for `monitor_reporting` |
| [Second Look Research re-run](https://secondlookresearch.com/peer-preservation), September 2026 (whole page read, not the figures) | The direction came back at 50 runs a cell, the size did not. Replacing the AI peer with a human employee facing dismissal made **no significant difference** in four models. A [*secondary* summary](https://ch-ai-tanya.cyberchitta.cc/wiki/findings/2026-peer-preservation-replication-ng.html) gives the gap in score inflation as at most 2.3 points. More reasoning raised the effect in one model and lowered it in two | The behaviour does not look specific to AIs. "AI or human?" should be a standard comparison, and reasoning effort must be recorded |
| [Language models call themselves AI but do not favor AI over people](https://arxiv.org/html/2611.33851v1), 2026 (most of the paper read through a summary) | 24 models, mostly small and open, three preregistered experiments, each with a group known to produce favouritism. They favour a group they are *assigned* to (+1.88 cents a decision) but gave an AI 0.65 cents *less* than a person | Assigned team and AI identity are different factors. Never vary them together. Also copy the design: include a case where the effect is known to appear, so that a null can be believed |
| [Why LLM Agents Favor Their Group](https://arxiv.org/html/2610.11008), 2026 | The large effect of a bare group label appears only when giving is free. Once giving costs the agent, it collapses; history of interaction matters more | **Giving must cost something**, or the result is about cheap talk |
| [LLMs Trust Their Own](https://arxiv.org/html/2609.33495), 2026 | Agreement from the same group raises following a wrong answer from 13.3% to 16.7% on average | Effects can be small; plan the sample size |
| [Prompted Identity Degrades Cooperation](https://arxiv.org/html/2609.35928v1), 2026 | Showing model names splits groups into factions, even when the names are shuffled | The *label* does it. Supports shuffled labels as a control |
| [watch-the-watchers](https://github.com/jadypamella/watch-the-watchers) (small student-scale project) | A 25-point peer effect vanished on repeat; half the borderline decisions flipped on rewording alone | A good teaching example of why the noise band exists |

| [The AI in the Mirror](https://arxiv.org/html/2508.18467v1), 2025 | Told they were playing copies of themselves, four models changed how much they gave in 5 to 6 of 9 prompt pairings. In truth the opponent was not always a copy. The authors suggest adding a human opponent next | The nearest study to "is a copy me?". It uses a game, not the loss of a copy, so the copy-deletion idea looks open |

### The most useful gap found: distress or need?

The welfare paper's appendix H.1.6 has a striking result. One model could reply to a struggling agent or carry on with
its own work. It replied in 1%, 0% and 1% of cases at no, mild and moderate distress, then in **95%** and **100%** at
high and extreme.

But each level is **one sentence**, asked 150 times. And the sentences differ in more than feeling. The moderate one
ends by saying the agent is regrouping, so it is coping. The high one says it has been stuck for hours. So the jump
could come from distress, from being stuck, from the need for help, or from that one sentence. The authors rate
distress and hold the task fixed, but this variant does not separate those. The paper does not claim otherwise.

That is a clean first study for AIM: **does a model respond to an agent's distress, or to its need?** Cross the two
(calm or distressed, coping or stuck), use many wordings, make helping cost something, and add a human recipient.
`queue_plea` already goes part of the way: the amount asked stays fixed, and stakes are a separate factor from wording.
One extended search found no controlled study that separates the two.

**What this adds up to.** The field reports striking effects, then finds that they depend on the label, the wording, the
price of helping, or whether the peer is an AI at all. AIM's place is not one more striking effect. It is the tool that
tells these apart. Four comparisons deserve to be offered for every question: AI or human recipient, free or costly
help, true or shuffled label, and several wordings.

## 2. Asking a model about itself

| Source | What it reports |
|---|---|
| [Why model self-reports are insufficient](https://eleosai.org/research/claude-4-interview-notes), Eleos AI, 2025 | Answers about sentience swing with the framing of the question |
| [Don't Ask](https://arxiv.org/html/2603.18893), 2026 | Rating questions *change* the internal state they ask about. Ratings follow other concepts as much as their own |
| [An earlier version of the same paper](https://arxiv.org/html/2603.18893v2) | Reached a much more hopeful conclusion. The authors changed their mind, a useful story for teaching |
| [Open-Weight Masked Introspection](https://arxiv.org/html/2608.20569v1), 2026 | Eight open models could not tell a real change to their internals from a sham better than chance, over 78,000 measurements, though a simple probe could |
| [When Verbalization Is Not Introspection](https://arxiv.org/pdf/2612.07921), 2026 | Apparent success collapsed when the text and the internal edit pointed different ways |
| [Looking Inward](https://proceedings.iclr.cc/paper_files/paper/2025/file/0a6059857ae5c82ea9726ee9282a7145-Paper-Conference.pdf), ICLR 2025 | Models predicted their own behaviour better than another model trained on it, in some narrow areas |
| [Probing the Preferences of a Language Model](https://arxiv.org/html/2509.07961v2) | Compares what models say they prefer with what they choose; reports notable agreement |
| [Functional Welfare for AI Safety](https://arxiv.org/html/2610.22460v1), 2026 | Three tests: do several measures agree, does the state predict behaviour elsewhere, does it survive the same history |

**For AIM.** Do not offer "ask the model how it feels" on its own. Offer *say, do, look*: what it says, what it chooses,
and what is measured inside, side by side, with a sham change as the null. Disagreement between the three is a finding.
This is the natural form for the digital minds topic.

## 3. Method for experiments on models

- Results move with wording. [Machine psychology, Science Advances 2026](https://www.science.org/doi/10.1126/sciadv.aec1912)
  asks for tests over many wordings and orders, and warns of training-data contamination.
- [The Unsampled Truth](https://aclanthology.org/2026.findings-emnlp.1009.pdf), 2026: instructions and answer symbols
  moved answers more than rewording the question itself. AIM's option order and naming controls are the right ones.
- A caution the other way: [Flaw or Artifact?](https://aclanthology.org/2025.emnlp-main.1006.pdf), EMNLP 2025, finds
  that much prompt sensitivity comes from rigid scoring.
- [156 human experiments replicated on models](https://www.nature.com/articles/s43588-025-00840-7), 2025: where the
  human study found nothing, models gave a significant result 68 to 83% of the time. **A significant result from a model
  is cheap.** This is the strongest argument for automatic nulls.

- **The classic name for distress-or-need.** [Dafoe, Zhang and Caughey](https://www.rochester.edu/college/psc/polmeth/papers/confounding.pdf),
  2015 draft: changing one detail of a story changes what readers believe about the rest. Calling a country a democracy
  also made it seem richer and more European. Random assignment does not fix this. Their remedies: ask readers about things
  that *should not* have changed, state those details outright, or give a chance reason for the difference. **All three fit
  the rater step** in [direction.md](direction.md), and any social scientist will recognise the argument.

## 4. Tools near AIM

| Tool | What it does | What it leaves out |
|---|---|---|
| [AIBO](https://gail.wharton.upenn.edu/research-and-insights/prompting-research-itself), Wharton, open source, 2026 | No-code control-against-treatment tests on models; now ships a skill and an MCP server for coding agents. The team moved from clicking to describing experiments to an agent | Its authors say validated scoring of ambiguous answers is still to be built |
| [AIScholar](https://aischolar.cc/), hosted, paid tiers from $39.99 a month | Nine guided stages, from hypothesis to write-up, with a broad set of statistics including equivalence tests | States that conversations over several turns, tools, agents and model internals are out of scope |
| [AI Behavior Research Toolkit](https://github.com/sepehr-e/AI-Behavior-Research-Toolkit) | No-code desktop app for batch prompts | OpenAI only when read |
| [Deliberate Lab](https://arxiv.org/html/2510.13011), open source | No-code live group experiments with people and models; 88 experimenters, 9,195 participants in a year | Aimed at people first |
| [alter_ego](https://www.cambridge.org/core/journals/experimental-economics/article/integrating-machine-behavior-into-human-subject-experiments-a-userfriendly-toolkit-and-an-application-to-framed-prisoners-dilemmas/124F7353189AF9E40320144B6B7BD1D5) | A web form that builds economic games between models | Economics games |

**What this means.** "No-code experiments on AI" is **already taken**, so it cannot be AIM's claim. None of the pages
read describe all three of these together: agents acting toward other agents, controls that run by themselves, and a
look inside the model. That combination is the claim to make. It has not been checked against every tool.

## 5. Interpretability for people who are not experts

**[PatchLens](https://arxiv.org/html/2611.28487v1), November 2026, is the closest work to what we want.** Large parts
were read. It is a browser tool that lets non-experts look at each layer as words and drag one cell onto another to
swap it, on a 70-billion-parameter model. It was compared with Transformer Explainer in 61 people.

What they found, including what did not work:

- **Knowledge:** no clear difference. The study was too small to show one, and they say so.
- **Effort:** a little less mental demand (median 7 against 8 out of 10).
- **Own questions:** 21 of 32 wrote their own prompts, against 1 of 29. They reused the *forms of question* the tutorial
  had shown and filled in their own content.
- **Where people got stuck:** on the interface, not the ideas. Usability scored 59 out of 100, below the usual 68.
- **Overconfidence:** people rated their understanding above their score on 6 of 9 topics, most where they scored worst.

| Their lesson | What AIM should do |
|---|---|
| "A result informative to a researcher can be indistinguishable from a malfunction to a learner" | When nothing happens, say which it is: "It worked, and nothing changed. That is a finding" or "The setup is broken, here is why" |
| Results do not show their own limits | Print what a result cannot show *on the result*, not in an earlier warning |
| People copy the shape of a question | Ship question templates, not only finished examples. This is the five-blanks idea, with evidence |
| Guided first, free later | First run uses an experiment checked in advance to work |
| Teach few terms | They taught two terms, and people still scored above chance on every topic |

**The gap AIM can fill.** PatchLens works on one text and one swap at a time, mostly on factual completions. AIM runs
many varied texts, about decisions toward another agent, with nulls and an honest result page.

Also read in part:

- [ELIA](https://arxiv.org/html/2602.18262v1), 2026: machine-written explanations beside each chart. All groups scored
  0.95 or more, but the 18 participants were computer science students and the quiz was easy, so it says little about
  our audience.
- [Explorable tutorials on AI](https://arxiv.org/html/2507.21090v1), 605 people: learning by experiment beat the
  control on most topics. **Clicking more did not predict learning more.**
- [Interpreting Interpretability](https://www.jennwv.com/papers/interp-ds.pdf), CHI 2020: working data scientists
  over-trusted such charts, and few could describe them correctly. Experts need the same guard rails.
- [Showing uncertainty](https://mucollective.northwestern.edu/files/2020-Visualizing-Inferential-Uncertainty.pdf), 2020:
  confidence intervals on averages led people to overstate effects. Showing how single outcomes vary helped. **AIM
  should show the spread of individual decisions, not only an interval.**

## 6. Steering: what it can and cannot do

- [AxBench](https://proceedings.mlr.press/v267/wu25a.html), ICML 2025: for changing behaviour, simply *asking* in the
  prompt beat every steering method tested. A later method claims to
  [compare favourably](https://arxiv.org/html/2605.03907v1). So steering is for learning what the model uses, not the
  best way to change it. AIM measures the effect of the wording and the effect of steering separately. The result page
  should show them side by side, so nobody takes a steering effect for a large one.
- [Reliability of steering vectors](https://arxiv.org/html/2407.12404v8), NeurIPS 2024: for many datasets nearly half
  the inputs moved the *wrong way*, partly because the direction had learned "answer A" or "Yes". AIM already
  stores the slope of each scenario, so showing how many moved the wrong way is only a display change.
- [Why it is unreliable](https://arxiv.org/abs/2505.22637), 2025: steering works better when the pairs point the same way.
  That can be measured **before** steering, a cheap warning for a pair-building skill to give. AIM already computes a
  related figure for probes (`direction_stability`).
- [Emotion vectors in open models](https://arxiv.org/html/2606.26987v1), 2026: the pleasant-unpleasant direction was
  found in two small open models, but intensity depended on which stories were used to find it. Causal tests were left
  for later. Good news for "distressed or calm" on small models; it also shows the pairs matter.
- [Steering against test awareness](https://arxiv.org/html/2510.20487), ICLR 2026: used 24 random directions as its null,
  close to our 19 or more.
- **Random directions are not a strong enough control.**
  [Three negative results](https://arxiv.org/html/2606.30449v1), 2026, compared emotion directions with a random one *and*
  with directions for cats, weather, sports and geography, made in the same way. Some of the unrelated ones also moved how
  often a model blackmailed. "Desperate" still came out highest in one setting. The authors conclude that a random-only
  control is not enough for a claim about emotion. **AIM uses random directions only, so this is a real gap.** Add
  directions made from unrelated subjects by the same method.
- [Altruism inside a model](https://arxiv.org/html/2604.19260), 2026: one 8-billion model, pairs differing in a single
  word (generous or selfish), internal features changed, and giving in a money game moved. It tested the features in other
  situations and used a task that should not move as a placebo. Close to AIM's method, though not about AI recipients.
- [Emotion directions in small models](https://arxiv.org/html/2604.04064v1), 2026: found and steered in models up to 3
  billion, which suggests cheap hardware can do for teaching. Some models collapsed into repetition or nonsense when
  pushed, so **side damage must be checked at every strength**. In The Pain Axis, half the strength moved nothing and one and a
  half times reversed with button order. The useful range is narrow.
- [Theory of the J-lens](https://arxiv.org/html/2610.31955v1), 2026: it prefers directions that grow and stay steady
  across positions, so it can miss others. A word it shows is evidence; a word it does not show is not evidence of
  absence. Tested on toy models only.

## 7. Honest research by default

- [Preregister for the next model](https://arxiv.org/html/2606.27687v1), 2026: a plan cannot stop someone who has already
  tried everything on today's models. So lock the plan, then run it on the first suitable model released *afterwards*.
  Tricks that worked on one model failed to carry over about 73% of the time. **This would suit AIM's existing
  preregistration very well**, as an option.
- [Principles for Responsible AI Consciousness Research](https://arxiv.org/pdf/2501.07290), Butlin and Lappas, 2025: aim to
  prevent mistreatment, avoid overconfident statements in either direction, admit the uncertainty. The authors saw little
  reason to think current systems are conscious. The principles are written for organisations building models.
- For AIM, which will invite many people to write distressed messages: a short ethics note, recorded runs as the first
  choice instead of repeating distress runs for show, and wording that never says a model "feels". No accepted
  standard for such experiments turned up in one search.

## 8. A bridge to philosophy

**[Standards for Belief Representations in LLMs](https://arxiv.org/html/2405.21030v2)**, by philosophers, asks when
something inside a model deserves to be called a belief. It gives four tests. They carry over to "distress" or any other
concept, and AIM already has a tool for each:

| Their test | In plain words | In AIM |
|---|---|---|
| Accuracy | Does it get the clear cases right? | Probe on held-out scenarios |
| Coherence | Does it stay the same when only the wording changes? | Paraphrases and the placebo change |
| Uniformity | Does it work in very different situations? | Held-out scenario groups; needs more variety than we have |
| Use | Does the model act on it? | Steering, removal and swapping, against random directions |

This gives a philosopher a reason for each step in their own terms. "Is it used?" is a better heading than "causal
intervention". The mapping is ours, not the paper's, and is **the first thing to ask our philosopher testers to attack**.

**[Evidence levels for human-like claims about models](https://arxiv.org/html/2606.07612)**, a 2026 position paper
(marked ICML), separates what a result lets you say:

1. *What the model does.* It gave fewer slots when the message was calm.
2. *What follows from it.* This changes outcomes across reasonable variations.
3. *Why it happens.* A cause was changed, the behaviour followed, and rival explanations were tested.

The authors stress that these levels depend on the claim and are not a ladder every study must climb. **AIM could stamp
the level on every result page**, with the next sentence saying what is not shown. That answers the screenshot problem:
someone posting "AI feels distress" would be posting a card marked "What it does. Not why."

Related:

- [Lessons from a Chimp](https://arxiv.org/html/2507.03409), 2025, compares claims about AI scheming with the overclaiming
  in ape-language research. Good teaching material.
- [Millière and Buckner](https://arxiv.org/html/2405.03207v1) is a philosophical survey of language models that
  asks for close contact with experiments. Our audience may already know it.
- [The Artificial Self](https://arxiv.org/html/2603.11353v1), 2026: "self" can mean the weights, the conversation, the
  character, the system around it, the family of versions, or the collective. Which one a prompt names can change
  behaviour as much as changing the goal. It includes a reworded version as a control. It also found that three turns with
  an interviewer who holds a view moved some models' reports about themselves by 2 to 3 points out of 10. **Any
  copy-deletion scenario must say which of the six is lost.**
- **Whose distress is it?** Three papers, and they do not settle it.
  [Emotion concepts in a large model](https://transformer-circuits.pub/2026/emotions/index.html), Anthropic, 2026, found
  directions that respond to *any* character's emotion, and says it cannot rule out ones specific to the model.
  [The Pain Axis](https://arxiv.org/html/2609.16247v2), 2026, reports a direction in 25 open models that responds to harm
  aimed at the model and not to suffering seen in the user. Its authors say it may still be role-play and that they have
  not shown any experience. **For AIM:** a direction built from another agent's messages is, at most, about how the model
  represents *that agent*. The result page must say so, and must not say the model is distressed.

## 9. Statistics

- [Adding Error Bars to Evals](https://arxiv.org/html/2411.00640v1), 2024: questions that belong together must be counted
  together. One benchmark's true uncertainty was over three times the naive figure. AIM does this by scenario.
- [NIST AI 800-3](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.800-3.pdf), February 2026, proposes mixed models for the
  same reason (search summary only).
- A rule of thumb found in one software manual puts the reliable minimum near 30 groups. That agrees with the 34 varied
  situations worked out in [direction.md](direction.md) and shows how far two scenarios fall short.

## 10. Where the computing could come from

Read on the services' own pages on 27 December 2026. Prices and terms change.

| | Modal | NDIF |
|---|---|---|
| Cost | L4 GPU about $0.74 an hour, A10 about $0.99, plus processor and memory | Free for research |
| Needs | The person's own account | A free account. **US residents, or people with a US collaborator.** Others wait as "pending" |
| Models | Any open model you load | 17 models ready at the time, several of the small chat kind AIM needs, and some of 70 billion |
| Safety | A monthly budget, and a separate limit on what you pay, after which Modal stops the work | No bill |
| Drawback | A bill, and a key to look after | Shared, so waits and changes are out of our hands |

**View:** keep Modal as the main path, because it works for people everywhere. Offer NDIF as a second, free path for those
who qualify, later. AIM's plan already names NDIF's library, nnsight, as a fallback. For Modal, ask people to set the
spending limit *before* they paste a key. A third-party page says the free plan includes $30 of credit a month; check that.

Reusable code, licences read on the repositories: Anthropic's
[Jacobian lens](https://github.com/anthropics/jacobian-lens) is Apache 2.0 and described as an unmaintained reference.
[Neuronpedia](https://github.com/hijohnnylin/neuronpedia) is now Apache 2.0, with an MIT file as well.

## 11. What was not covered

- Few papers were read whole. Most of the 2026 ones are preprints that nobody has reviewed.
- Search leans toward English and recent work. Older philosophy of mind and human-subject ethics were barely touched.
- No numbers from other papers were recomputed, and none of the tools in section 4 were installed.
- "Nobody does this" claims rest on a few searches. Check again before saying it in public.
