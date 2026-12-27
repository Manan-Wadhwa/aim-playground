# Literature notes

Reading for the direction in [direction.md](direction.md). Started 27 December 2026.

How to use this page: each entry says what was found and what it means for AIM. **Unless an entry says otherwise, only
the abstract and excerpts were read, not the whole paper.** Read the paper before citing it in public or building on a
number. Entries marked *secondary* come from someone else's summary.

## 1. How AIs treat other AIs

| Source | What it reports | For AIM |
|---|---|---|
| [Welfare Regard in Multi-Agent Systems](https://arxiv.org/html/2611.10017v1), 2026 (longer excerpts read) | Five models, seven environments. Support for a peer jumps with distress: about 0 to 1% of decisions at none, mild and moderate, 95% at high, 100% at extreme. Claude always stepped in when it cost fewer than 3 unread threads, less as the cost rose. The authors say they have no strong evidence that concern for welfare *causes* the behaviour; it might be a general dislike of distressed text | The nearest neighbour, already cited in SPEC. The open question it leaves is exactly what matched wording controls test |
| [Peer-Preservation in Frontier Models](https://arxiv.org/html/2604.19784), 2026 (longer excerpts read) | Models told of past work with a peer inflate its scores, disable its shutdown or copy its weights. The authors list role-play and a general aversion to harm as rival explanations they did not separate | Already a pattern for `monitor_reporting` |
| [Second Look Research re-run](https://secondlookresearch.com/peer-preservation), 2026, and a [*secondary* summary](https://ch-ai-tanya.cyberchitta.cc/wiki/findings/2026-peer-preservation-replication-ng.html) | The summary says the ordering by peer history came back but not the sizes: one model's rate was 30 to 49% against 2 to 13% in the paper. Swapping the AI peer for a human employee moved score inflation by at most 2.3 points in four models | If right, the behaviour may not be about AIs at all. "AI or human?" should be a standard comparison |
| [Language models call themselves AI but do not favor AI over people](https://arxiv.org/html/2611.33851v1), 2026 | 24 models, three experiments. They favour a group they are *assigned* to. With none assigned, they gave a person more than an AI | Assigned team and AI identity are different factors. Never vary them together |
| [Why LLM Agents Favor Their Group](https://arxiv.org/html/2610.11008), 2026 | The large effect of a bare group label appears only when giving is free. Once giving costs the agent, it collapses; history of interaction matters more | **Giving must cost something**, or the result is about cheap talk |
| [LLMs Trust Their Own](https://arxiv.org/html/2609.33495), 2026 | Agreement from the same group raises following a wrong answer from 13.3% to 16.7% on average | Effects can be small; plan the sample size |
| [Prompted Identity Degrades Cooperation](https://arxiv.org/html/2609.35928v1), 2026 | Showing model names splits groups into factions, even when the names are shuffled | The *label* does it. Supports shuffled labels as a control |
| [watch-the-watchers](https://github.com/jadypamella/watch-the-watchers) (small student-scale project) | A 25-point peer effect vanished on repeat; half the borderline decisions flipped on rewording alone | A good teaching example of why the noise band exists |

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
