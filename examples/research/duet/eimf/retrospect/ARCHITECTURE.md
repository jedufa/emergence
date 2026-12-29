# Finding a capability after its family disappears

**Emergence • historical investigation and interpretability • 29 December 2026**

**Implementation update.** [The completed studies](FINDINGS.md) exercise
the path from a formula through archived births to new paired introductions.
[Batch reproduction](BATCH.md) binds the source-specific readers and checks
overlapping results. The design below also includes future work.

## The decision

EIMF includes a [read-only historical analysis path](README.md) alongside Investigator. Given a decision, it should produce the smallest explanation we can check, search for the same behavior in earlier worlds and test the consequences of changing one event. Give it a second entry point for a proposed behavior with no known survivor. The CPU readers work from a retained capture or a replayable origin with original census checks. Keep the simulator, grant system, reference evolution, remote submission and fitness unchanged.

This is worth doing now. The prototype found the same food rule in 289 of 1,024 historical colonies. Only 14 still had a continuous path from their first carrier at the cutoff. In 203 colonies the rule remained but nobody alive was descended from the first carrier. A search through winning genomes alone would misdescribe how often the solution disappeared and returned.

A second scan recovered seven naturally occurring single-bit changes in three eight-row populations that gave a specific refusal a different meaning. None of the seven uninterrupted lines reached the final census. On the original individual's encounter sequence, four never reached a differing state, one reached it without choosing differently, and two made an immediately beneficial first different choice. When replaying those same seven births with fresh randomness the point estimates favored the observed edit in all seven cases by 1.56 to 5.08 percentage points for family presence at 512 ticks. Five changes came from the same population. The weakest contrast is noisy. These are conditional diagnostic estimates. They do not constitute seven independent confirmations.

Start by asking the analyst to choose a claim. “This memory cell affected that decision”, “this controller implements this rule”, “a family with this rule reached a quarter of the population” and “this edit usually improves establishment” have different evidence requirements. Each can succeed when the next fails. Nothing in this design infers sentience.

## 1. What an explanation has to preserve

Think of the controller as a small calculator with private state. Freeze the inherited parameters g. On a given step the calculator sees a permitted observation x, body inputs b and its current private state h. It chooses an action a, the world pays a consequence r, and the next state is computed at the controller's actual update phase. With the phase included in the state, the complete recurrence is

    (next internal state, emitted values) = F[g, phase](internal state, permitted input).

Unrolling this function reproduces a trajectory when its inputs and initial state are supplied. Predicting a whole history additionally requires environment transitions, other agents, scheduling and random draws. For a useful explanation, look for a simpler state z = π(h), a smaller transition f and an output rule d. Require both the output and the updated meaning to agree on every reachable step in the named domain.

    d(π(h), x) = selected output of the real controller
    π(next(h, x, r)) = f(π(h), x, r)

“Selected output” might mean a complete numerical score, an action including tie priority, or whether the choice is profitable. Proving action equivalence does not prove equal scores, equal internal mechanisms, equal reaction to a memory swap or equal ease of mutation. Two machines can implement the same rule with different wiring and different one-edit neighbors. Keep both identities. An equation that matches one trace is a candidate until it survives a broader test.

### A worked rule for the four-row food table

Use p for the preferred sign (A or B), v for the prediction that a pause reverses the payer, b for blank, and l for a harmful gathered meal. Both signs are binary. A meal is gathered exactly when the cue equals p and it is not blank. In this world there is one blank per interruption. The new preference is p XOR (b AND v) XOR l. The new reversal prediction is v XOR l. A refusal supplies no feedback about the food. Here b and l cannot both be true.

Pool 7000984, serial 151943 starts at B and steady. Its four raw states 0,1,2,3 mean respectively B steady, A switching, B switching, A steady. The only inherited edit is at bit 53. In raw state 3 a blank retains state 3. The parent would have entered state 1. Both states still prefer A. A later blank reveals the changed prediction. The executable checker visits 12 combined controller, formula and food-context nodes and verifies 56 edges in the unrestricted outcome contract. A local change of one edge can therefore be described as a change in what a pause means.

### A worked rule for a recurrent W32 controller

Each arithmetic update uses the old vector for every row, then clips each integer sum to [−1023,1023]. At decision time, ordinary scores combine with votes determined by the signs of the rows. Preserve the actual zero convention, gain 96, all seven scores and the first maximizing action. Record exactly when score inputs and feedback are injected. Plain W32 has a strictly lower-triangular path. The historical recurrent build under examination adds diagonal connections. A feedforward memory bound cannot be applied to that variant.

For the detached case at tick 57,596, origin 1728834538, UID 160214, the first row obeys a′ = clip(−x−a). The two histories leave a at −30 and −35 after a common delay. For the next eight inputs restricted to integers 54 through 62, the remaining rows admit bounds that reduce the even-step decision to one comparison. Gather when a at that even step is at least zero. Rest wins on the odd steps. Each pair of inputs adds the first minus the second to a. Three pairs add at most 24. Four copies of (62,54) add 32. The two values become +2 and −3, producing gather and rest. Only 45 of 43,046,721 length-eight words in the band split the decision. Shorter words cannot. These are counts of words, not ecological probabilities. The formulas and the scope of the calculation are in [the worked explanation](EXPLAIN.md).

A second apparently similar case has an unbridgeable score margin under fixed ordinary scores. These two witnesses belong in the permanent regression set. One requires a carefully chosen continuation, the other supplies a real exclusion. Neither establishes that the detached inputs describe a living trajectory.

## 2. Store three identities and a scope

**Source identity** binds a commit and tree, generated source and transformations, controller layout, input vocabulary, observation timing, constants, score and tie semantics, random generator and stream allocation, checkpoint format, executable configuration and evaluator version. Preserve CPU or GPU as the backend. A validated parity receipt can connect them for the exact contract it tested.

**Behavior identity** is the normalized, minimized action machine with its birth state, output alphabet, allowed input generator and clock. For a deterministic finite controller, enumerate reachable states, partition initially by outputs, split by successor classes until stable, then number classes breadth first in fixed symbol order. Use the resulting bytes for equality. A digest accelerates lookup. Verify actual canonical bytes on a hit. Relabeling private rows cannot change the result. Optionally group reflected A/B starts for retrieval, retaining the actual orientation in each record. Keep a distinct group for a weaker, physically constrained equivalence.

**Historical identity** fixes study, independent origin, epoch, branch path, tick, simulator phase, serial and parent serial. Include schedule polarity, probe, intervention, continuation, random tape and draw coordinates for derived records. A slot identifies a location at an instant. Reusing the slot starts a different life. Record the birth proposal before placement, including the newborn killed by another newborn that same tick. The natural birth ID survives a counterfactual only up to the fork. Assign new branch identities to later births even if their serials happen to coincide. Use deterministic order by the full tuple. Store 60-bit genome words as decimal strings or binary blobs to avoid JavaScript rounding.

**Scope** names the permitted histories and the endpoint. Keep a historical trace, a finite test panel, all strings accepted by a stated food generator, the unrestricted feedback language and the live interacting ecology distinct. A match for all arbitrary outcomes implies a match on a subset only if decoding and start semantics are identical. A difference on an impossible word has no physical interpretation. Adding costs, death, newborn reset or a multi-blank interruption can change the answer. Save the exact scope with every verdict.

## 3. Execution path

1. **Resolve a case.** Load the existing blind draw or the requested historical population. Refuse to silently resample. Check source, schema and capture digests. Classify availability as replayable, capture only, terminal only, report only or missing. A summary can support reported totals. It cannot supply hidden states or a vanished ancestor. A replay whose snapshots match is a reconstruction, not a contemporaneous birth log.
2. **Decode once.** A versioned adapter supplies birth state, legal input generator, controlled step, observation of scores and actions, terminal policy and edit locations. The W32 adapter delegates to the original native actor for differential checks. The D2 four-row and eight-row adapters have separate clocks, action masks, state updates and mutation rules. D4 requires its own validated adapter. Never hand a hidden payer, future shock, random tape position or assigned task label to the controller.
3. **Propose a formula.** Start with a known rule, a minimized table, a sign or margin argument, a recurrence or a candidate inferred from observations. A candidate may also come from unexplained recovery or recurring anomalies. Search only isolated diagnostic copies. An approximate fit may rank leads and must carry its sample, held-out errors and first failure.
4. **Try to refute it.** Run the original and the proposed rule in lockstep. Track both private states plus all environmental memory needed by the generator. Use common inputs until the first distinct action. A breadth-first search returns a shortest distinguishing sequence on a finite alphabet. A positive proof is a closed set containing the start, equal outputs and every successor. Validate certificates with a second implementation. Equal sampled actions are not a proof of closure.
5. **Find historical entries.** Scan founders, then only changed children, inheriting a cached result across exact copies. Key the cache by full model and domain identity as well as genome. Recheck from the newborn start. On a nonmember-to-member edge open an entry, and pass that entry ID through uninterrupted membership. A mutation that retains the policy can preserve the entry even when it changes the word. A loss and subsequent return open a new entry. Track all descendants separately, including descendants that change policy. Count family extinction at a settled tick boundary after queued placements. A policy present again with no descendants of the first carrier has a distinct history from uninterrupted preservation.
6. **Locate the first use.** Trace the altered field, the first distinct internal state, the first differing score, the first changed winner and the first physical payoff. Mark which of those events were actually observed. The inherited edit can first affect a decision in another generation. Private state still starts afresh in these newborns. A dead newborn can have the mechanism and zero behavioral evidence.
7. **Intervene at the appropriate scale.** Swap one internal component with a matched copy, restore it, and perform an identity copy as a sham. For an inherited edit also revert the child to its immediate parent word. Preserve energy, start phase, surroundings and hidden state unless one of them is the intervention. For a placement accident consume the original draw and alter only its target. Record the occupant displaced instead. Continue normal mutation and future eviction. Supply both the exact original suffix and fresh paired continuations when interpreting success.
8. **Report the first supported limitation.** Identify missing observation, disconnected path, insufficient representation, unreachable state, lost retention, failure of integration, insufficient score margin, no measured benefit, rare discovery or poor establishment. Never infer a cause solely because a later test failed. If the necessary earlier evidence is missing, say which link remains open. Update a capability profile only through the existing EIMF evidence process.

## 4. Handling scale and negative results

For two finite machines and a finite environment, a direct search visits at most the product of their state counts times the environmental states. Runtime adds the number of symbols. The eight-state historical matcher exploits minimality. After a signed birth the same candidate row cannot represent two distinguishable reference rows. Count necessary action masks, traverse the candidate and reference together and reject the first conflicting assignment. A screen is allowed to discard a candidate only with a proved necessary condition. Verify screens on all reference classes, neighboring edits and the endpoint census.

W32 cannot be handled by eagerly materializing every vector. First prune rows with no path to a relevant score. Bound action margins using integer votes and the exact tie order. For a fixed gap detect a repeated paired vector and prove the periodic tail. Explore short reachable distinguishing futures. If that stalls, try an invariant region with a constant decision over its sound enclosure. For the stronger method partition the decisive row intervals until each box certifies the same winner or the evidence budget is exhausted. Evaluate both copies and identify allowed common continuations. Any inconclusive overapproximation stays open. Charge explored states, peak bytes, wall time and reason for stopping.

Use separate verdicts for verified agreement, an explicit disagreement, an exhausted budget, missing source and failed parity. Never cache an unknown as a negative. A certificate claiming no live advantage cannot be obtained from a detached action proof. A failed optimizer says nothing conclusive about impossibility. For a hard lower bound on controller size, exhibit reachable histories that a shared legal future can distinguish pairwise, then check an actual implementation at the upper bound. Changing the target may remove the lower bound.

## 5. Data and recovery

Avoid a permanent tick-by-tick trace of every organism. These two four-state cohorts alone contain 293,164,772 births and 22,522,896,245 individual decisions. Even sixteen bytes per decision would consume about 336 GiB. A formula discovered tomorrow may not be covered by today's index. Preserve a deterministic recovery route where authorized.

**Minimum persistent input.** Retain the source and build identity, origin inventory, environment and controller settings, seed and stream definitions, observation clock and original verification digests. When future replay cannot be guaranteed or is too expensive, protect periodic full checkpoints with body and private state, identities, pending queues, environment, all generator states and offsets, and a short parent-edge log between checkpoints. An initial seed alone is inadequate when code, initialization, ordering or generator allocation can change. Determine spacing from a measured worst-case segment replay time and the storage allowance.

**Working evidence.** During a scan, persist a chunk receipt, inventory, compressed gains, competing hypotheses, representative counterexamples and exact intervention capsules. A capsule needs the pre-event world or an unbroken replay reference, queue position, original and modified field, start/end checks, controller words, relevant state transitions, competing scores or actions, and all derived branch keys. Chunk by independent origin. Write to a temporary path, check counts, close, digest and atomically publish a receipt. Resume only verified chunks. Deduplicate using full identity, quarantine conflicts and keep a durable failure ledger. Losing the worker before a receipt must produce neither a new count nor a new remote attempt by default.

**Finalized output.** Respect the project's self-contained Markdown closeout. Report coverage, exact claims, limitations, sources, capsule IDs, integrity checks and what was retired. Keep small reviewed fixtures under the project's fixture policy, separate from active evidence. Do not silently erase material still needed to support a claim. Once the only replay material is retired, downgrade future availability. Never imply that a hash or a story can regenerate missing rows.

## 6. Implementation and extension points

**Decision evidence.** The [explanation reader](explain.py) joins the existing Investigator draw to captures by study, tick, origin and UID. It verifies the original selection digest. A separate export under a different study identifier selected 28 and 11 again but only three from each wave overlapped. Reusing the counts would silently change the subjects. The two hidden-state cases have [an optional native cross-check](check_native.py).

**Historical search.** The [four-row reader](d2/README.md) uses exact action graphs for unknown rules. Its sweep compares full canonical bytes across origins. The [eight-row reader](eight/README.md) asks a different question about 68 reference languages. These adapters isolate the archived research revision from the current threshold implementation. Preserve their clocks, score and tie semantics, and rule-specific definitions of family continuity.

**Mechanism and effect.** The [recurrent W32 screen](w32/README.md) rebuilds an unselected roster, discovers separating continuations and simplifies controllers. The [displacement experiment](d2/DISPLACEMENT.md) restores one birth, substitutes a parent copy and exchanges an internal state in both directions. Each computation returns its own evidence record. A shortest separator and a realized ecological choice are different endpoints.

**Records and review.** Every public reader uses the existing EIMF envelope, an explicit schema version, disabled execution authority and a deterministic payload digest. A repeat compares every payload byte. Unknown budgets and unavailable archives stay distinct from verified exclusions. The catalog query also binds a separately reviewed reference digest. Results can inform a desk review. No reader schedules experiments or affects the simulator.

**Next adapters.** D4 and the device runner need separate input and state contracts, observation-on/off comparisons, source receipts and a differential replay before interpreting their choices. The remote mixed-study summary strips individual cases. Keep that contract intact. An eventual bounded read operation can return counts, short explanations and explicit references to authorized captures. Reuse the existing pipeline and grant controls. Missing checkpoints remain missing.

**What to defer.** Generic symbolic regression, automatic genome edits, a centralized event warehouse and any composite intelligence leaderboard have no role in this first release. The main scientific question is where an existing mechanism fails to become useful or established.

### A second identity for the same behavior

A canonical action graph suffices to find behaviorally equivalent arrivals
on its declared input domain. It cannot replace the genome in a mutation
experiment. The [two arrivals in 6000154](timing/README.md) still behaved
identically after every corresponding legal single edit. Two edits exposed
a formerly silent difference. Store both identities and the mapping back
to the birth. A replay key needs the source and simulator revision, origin,
arm, proposal serial, parent, exact genome, birth phase and branch, plus
the random stream position or a reproducible way to reconstruct it.

The study [index](receipts.sha256) binds a fixed historical analysis and
a separate prospective sample. Recomputing a 13-record batch compares
origin identities, two independent rule searches, two histories of the
same rule, and frozen placement and timing assignments. Checking previously
saved receipts verifies content only. Both operations are read-only with
respect to reference worlds.

## 7. Research decisions after the first implementation

- **Can evolution find it?** For each mechanism compare a hand-checked legal implementation, isolated search with a recorded evaluation budget, ordinary independent evolutionary histories, and establishment under competition. Keep constructed and optimized controls outside the reference population. Report per-assigned-origin and per-eligible-origin results separately.
- **Which memory is worth having?** In the eight-row problem first examine the one-bit difference in recognizing when a new pause begins. It can matter more than keeping another fact about food. Then ask what is gained by adding capacity. Compare equal costs, mutation opportunities, sensory information and opportunity to receive feedback. Avoid using an exact ten-state lower bound for one rule as a general claim that eight rows cannot learn.
- **Was the timing wrong?** Compare a particular accident, new tails conditional on the same birth and a transplant into previous or later crowds. Future crowds can already contain consequences of the original event. A true test of a historical window needs independently evolved backgrounds and predeclared introduction times, including no introduction, neutral sham and parent-copy controls. Keep the ecology and available physical advantages fixed.
- **Are we missing another strategy?** Maintain an unselected sample of extinct and surviving populations. Search for recurrent residuals after simple rules, unexplained robustness and environmental changes that preserve a benefit after the actor disappears. Discover patterns on one set and freeze a falsifiable rule before independent replication. Reserve a random audit budget for histories that no existing formula flags.

## 8. Research sequence and remaining acceptance checks

**Decision checks.** Use two public W32 cases and the deterministic D2 fixture to agree the contracts. In W32, validate all score terms, saturation, zero and ties against the actual CPU actor. Retain the first 609 scalar proofs as a baseline for [all 824 explanations](w32/README.md). From single shared offers, the simplest template has the form “the new number equals a symbol-dependent constant minus the previous number, clipped to bounds”. The 609 are complete-offer explanations from specified states. An exact whole-brain interpretation would require checking a wider domain. Demand one shortest positive history, one negative margin proof, one open-budget result and one shammed intervention in continuous integration.

**Historical checks.** Add historical recovery and an independent checker. A feature that can only find the final winners fails acceptance. Include the immediate eviction of 151943, its state-3 update, delayed response in 152446, and a birth queued behind a disappearing parent. Run the exact restored 249 pedigree, including the two different genetic changes at bits 74 then 51. Store receipts only after all historic checkpoints pass. Test corrupting an event ID, crossing two polarity labels, duplicating a gain across chunks, dropping an empty origin, reporting a final draw as a full census and asking for evidence on a report-only history.

**Prospective work.** Move from the selected 249 example to a prospective, independently chosen panel. Predefine candidate opportunities by the functional handling of a refusal between pauses, without using final survival. Include every eligible gain, even a same-tick loss. Measure coverage over assigned origins, how often the changed transition was read and how often the later decision actually mattered. Branch just before the relevant inherited edit and preserve a parent-copy, observed edit, sham and functionally neutral edit where one exists. Repeat at a predefined set of opportunity times. In a separate controlled-feedback copy expose the mechanism even when the actor would never sample again. Keep the autonomous results separate. Compare the earlier and later crowds only within matched independent origins, and report conditional probabilities when eligibility is sparse.

The reason to prioritize this panel is empirical. In the exposed mixed population 9300249 the actual newborn at branch tick 261,055 carried the later refusal rule. Restoring one ancestral bit raised family presence at 512 ticks from 160 to 206 of 1,024 matched fresh futures. It helped in 84, hurt in 38 and made no difference to presence in 902. The difference is 4.49 percentage points with a paired Monte Carlo standard error of 1.07 points. This prior-informed example motivates the panel. Its 1,024 continuations do not estimate the number of independent evolutionary origins needed. Estimate origin-level variance and eligibility in a pilot, freeze a minimum useful effect, then set the replication budget from those quantities. Do not select only the successful descendants or treat repeated tapes as independent origins.

**Decision after the panel.** If the distinction rarely becomes observable, examine ecology and sampling opportunities. If observable but never recorded, investigate the update path or its mutation neighborhood. If a legal solution needs more states than are available, first check whether a different strategy meets the physical target. If a one-bit solution is already accessible and useful yet repeatedly disappears, measure establishment and clonal interference before expanding the brain. Keep changes to sensory access, state capacity, mutation and ecology in separate experimental copies.

## 9. Scientific precedents and limits

[Blount, Borland and Lenski, 2008](https://pubmed.ncbi.nlm.nih.gov/18524956/) motivates the distinction between replaying a historical opportunity and inferring a general law from a survivor. [Weiss, Goldberg and Yahav, 2018](https://proceedings.mlr.press/v80/weiss18a.html) use counterexamples to improve finite descriptions of recurrent systems. Here exact integer access also lets us verify closure on a declared language. [Geiger and colleagues, 2025](https://www.jmlr.org/beta/papers/v26/23-0058.html) motivate testing whether a simplified account preserves the effects of interventions. These are methodological precedents. The [research record](RESEARCH.md) separates earlier exploratory measurements from checks reproduced here.
