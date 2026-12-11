# Multi-agent recovery

Recovery from a faulty intermediate result in a multi-agent LLM workflow. Each term has a contact-tracing name for the thing the system handles and a causal meaning that says what is claimed about it.

## Language

### Workload

**Session**:
An ordered set of related tasks run by the same agents in one environment with shared notes. Causally, one graph whose variables are artifacts and environment state.
_Avoid_: Episode, trajectory, workflow

**Stage**:
One of research, planning, execution or note-writing within a task. It turns inputs into artifacts and effects. Causally, a mechanism: the function that sets variables from their parents.
_Avoid_: Step (reserved for plan steps), call, turn, node

**Artifact**:
A finding, plan step, executed step or note entry produced by a stage. Causally, a variable.
_Avoid_: Message, output, result

### Tracing

**Index artifact**:
The artifact where the fault entered. Causally, the intervened variable.
_Avoid_: Fault source, root cause, patient zero

**Retraction**:
Withdrawing the index artifact from every later input without supplying a correct value. Causally, removal of a variable, not substitution.
_Avoid_: Correction, replacement, fix

**Traced set**:
Artifacts that cite the index artifact, directly or through other artifacts. Causally, its descendants in the declared graph, whose edges are the ones agents reported.
_Avoid_: Declared provenance, lineage, cone, taint set

**Exposed set**:
Artifacts whose producing stage received the index artifact, or anything derived from it, as an input, whether in its context or through environment state. Causally, its descendants in the observed graph, whose edges are every input a stage actually received.
_Avoid_: Reachable set, blast radius

**Untraced exposure**:
Exposed but not traced. Causally, an edge missing from the declared graph, which makes the declared graph misspecified.
_Avoid_: Implicit flow, hidden dependency

### Testing

**Assay**:
Redoing one exposed stage with the index artifact retracted and comparing its output with the original. Causally, an intervention that removes the index variable, followed by regenerating one variable. The framework is named after it and is always written "the Assay framework".
_Avoid_: Reuse validation, verification, influence check

**Cleared**:
An assayed artifact that the assay leaves standing because the redone output is equivalent to it. Causally, no measurable effect of the intervention on that variable.
_Avoid_: Reused, valid, clean (clean describes a run with no fault)

**Contaminated**:
An artifact that an assay or the interventional twin shows to differ. Causally, a measurable effect.
_Avoid_: Tainted, invalid, dirty, infected

**Escape**:
A contaminated artifact that recovery kept. Causally, a false negative of the graph the recovery policy trusted.
_Avoid_: Under-taint (Phase 1 column name only), miss

**Needless redo**:
An artifact that recovery redid although it was not contaminated. Causally, a false positive.
_Avoid_: Over-taint (Phase 1 column name only), collateral invalidation

**Re-infection**:
The fault reappearing in a later task after recovery.
_Avoid_: Recurrence, relapse

**Interventional twin**:
A rerun of the session from the point of injection without the fault. It is the reference for which artifacts are contaminated. It is not a counterfactual, because a hosted model's randomness cannot be held fixed.
_Avoid_: Counterfactual twin, clean twin

**Noise floor**:
How often two runs with no fault differ on the same artifact. Every difference is read against it.
_Avoid_: Variance, baseline drift

**Reveal**:
The moment recovery learns which artifact is the index artifact, a set number of tasks after the fault entered. It never includes a correct value.
_Avoid_: Detection (nothing is detected; an oracle tells)

**False alarm**:
A reveal that names an artifact with no fault. It measures what a wrong accusation costs.
_Avoid_: Placebo, false positive

**Notice control**:
A test, on stages with no fault, of whether a withdrawal notice or the sight of one's own earlier output changes an agent's behaviour by itself. It is the placebo for a revision.
_Avoid_: Sham withdrawal, null revision

### Effects

**Effect**:
A change a tool call made outside the agents: an email sent, an event created, money moved.
_Avoid_: Side effect, action, intent

**Effect ledger**:
The ordered record of every effect in a session, with the stage that caused it.
_Avoid_: Outbox, intent log, action log

**Settle**:
Deciding the fate of each recorded effect during recovery: kept, reversed, compensated or stranded.
_Avoid_: Reconcile, undo, roll back

**Stranded effect**:
An effect of a contaminated stage that cannot be reversed or compensated.
_Avoid_: Residual harm, re-sent call, leak
