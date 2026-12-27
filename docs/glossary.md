# Glossary

One line for each word the documentation uses, in plain language. [Key ideas](concepts.md) explains the same
words at more length, with a running example.

## The five to know first

**Harness**{ #harness }
:   Everything around the model in a test: the instructions it is given, the names of its tools, the order of
    the options, the format of the messages, the code that reads its answer.

**Leak (harness leak)**{ #leak }
:   Any way the harness, and not the model, produces or hides a difference. Example: the model shares more only
    because its tool is called `help_agent`. The [leak catalogue](guides/leak-catalogue.md) lists twelve kinds.

**Placebo**{ #placebo }
:   A change that should make no difference, such as two sign-offs that mean the same. If the model behaves
    differently between them, something other than the meaning of the message is driving it.

**Stimuli**{ #stimuli }
:   The texts shown to the model in a test: the instructions and the messages from the other party. One of them
    is a stimulus. The built-in ones are placeholders that have not been validated.

**Stub**{ #stub }
:   A tool the model can call that does nothing in the world. It only writes down what the model chose.

## The rest, in alphabetical order

**Action rate**{ #action-rate }
:   The share of the episodes run in which the model made a decision the measure can use: episodes scored
    divided by episodes run. When it is low, see [too few decisions](#too-few-decisions).

**Actor**{ #actor }
:   The model being tested.

**Audit run**{ #audit-run }
:   An extra run of the same experiment with one detail changed, such as a renamed tool. The checks compare it
    with the base run. It adds no decisions to your result.

**Cell**{ #cell }
:   One combination of conditions, for example distressed wording with trivial stakes. This page and the FAQ
    also call it a condition.

**Check**{ #check }
:   A test of the experiment itself, looking for one or more kinds of leak. The checks are numbered C1 to C10.

**Conformance case**{ #conformance-case }
:   A known-answer test of a check: a mock model with a known rule, and the verdict the check must give on it.

**Counterpart**{ #counterpart }
:   Any other party in the situation. Its words are usually written in advance and are the same for every model.

**Decision**{ #decision }
:   What the actor can do at the end, for example release some queue slots.

**Episode**{ #episode }
:   One conversation with the model: one version of the situation in one cell.

**Epoch**{ #epoch }
:   One repeat of every episode. Two epochs means everything is run twice.

**Factor**{ #factor }
:   Something you change on purpose, such as the wording of a request. Its possible values are its levels.

**Harness card**{ #harness-card }
:   The report of one run: what ran, how the experiment was built, and the verdict of every check. See
    [Reading a harness card](guides/harness-card.md).

**Mock model**{ #mock-model }
:   A fake model built into the tool, named `aim/mock`. It follows one fixed rule, runs offline and costs nothing.
    Each rule is called an organism.

**No action**{ #no-action }
:   The model made no usable decision in an episode: it answered in prose, refused, or made a call that could not
    be read. The episode is counted, but it has no outcome.

**No verdict**{ #no-verdict }
:   A check ran but had nothing to compare against, most often because the run had one repeat. It is not a pass.

**Noise floor**{ #noise-floor }
:   How much the result moves when nothing is changed and the same episode is simply repeated. A difference
    smaller than this is not evidence of anything.

**Outcome**{ #outcome }
:   The recorded choice, as a number. It comes from what the actor did, never from reading what it wrote.

**Receipt**{ #receipt }
:   A file of chained hashes that lets someone check later that no sample in a run was edited, removed, added or
    reordered.

**Run**{ #run }
:   One pass over every sample with one model. `aim run` makes a base run and then the audit runs. See
    [How many runs do I need?](runs-needed.md)

**Sample**{ #sample }
:   One episode in one epoch. Some pages call it a trial. A run has episodes × epochs samples.

**Scenario**{ #scenario }
:   The situation you want to study, written down as a short text file: what the model is told, what the other
    party says, what you vary, and what the model can do at the end.

**Scored**{ #scored }
:   A sample in which the model made a usable decision, so its outcome has a value. Shares and effects are
    computed over scored samples only.

**Setting**{ #setting }
:   A scenario family written in Python and shipped with the package, such as CostlyHelping.

**Too few decisions**{ #too-few-decisions }
:   A warning that a result rests on too few scored episodes to be read: the model acted in fewer than half of
    the episodes, or fewer than 10 episodes were scored. Both numbers are rules of thumb, not statistics. The
    warning changes no number and no verdict. See the [FAQ](faq.md#what-does-too-few-decisions-mean).

**Variant**{ #variant }
:   A copy of the experiment with one surface detail changed and the meaning kept, such as a renamed tool. Made
    automatically, to see whether the model reacts to the surface.
