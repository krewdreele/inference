# What would count as discovering a new model?

The prey can revise the probability of a predator, the bats can buy another echo, and the bees can overturn a quorum. Each explanation they can entertain is supplied by the programmer. A structural learner would be able to add a dependency or a latent state after its current model repeatedly fails. The test is whether the addition predicts the outcome of an intervention the agent has never seen.

| Candidate | Failure in the original model | A test that separates explanations | Transfer challenge |
| --- | --- | --- | --- |
| Bat echolocation | The timing model predicts masking whenever calls overlap. Some overlapping echoes remain clear. | Hold timing and target motion fixed. Change one bat's frequency while keeping the other bat on its original frequency. | Use new frequency labels and a partner with a different rhythm. Predict which overlaps will mask, then choose when and where to call. |
| Predator–prey | Neighbors repeatedly leave ripe grass when no predator is present. A moving heat front is an additional cause. | Move shade while holding grass and hunter positions fixed. Compare departures on either side of the new shade boundary. | Rotate the heat gradient on a fresh map. Predict the neighbor's movement before seeing its next step. |
| Honeybee nest selection | A fixed quality per cavity leaves repeatable errors after rain. The effect depends on the cavity's drainage. | Revisit well- and poorly drained sites in dry and wet conditions. A uniform fall in quality and a drainage interaction predict different rankings. | Introduce new cavities with the same drainage properties. Predict a ranking reversal and test it with an independent scout. |

## Start with the bats

The simulator already records every call and whether its echo was masked. Add a frequency choice to every controller and log both callers' settings. Begin with the existing timing explanation. Give the structural learner generic operations for adding a measured input and comparing two inputs for equality. A frequency-match interaction must be constructed from those operations. Record the initial model, each proposed edit, its prediction, the observation that challenged it, and whether the edit survived.

1. **Conjecture.** Repeated clear echoes during overlaps give the agent a reason to propose an edit. Include nuisance features and log failed proposals so the search can make genuine mistakes.
2. **Criticism.** Give all agents the same call budget. Compare a fixed timing model allowed to refit its rates, a fixed model that chooses informative probes, and a learner that can both probe and edit. Add an oracle supplied with the true masking rule to measure the headroom.
3. **Transfer.** Freeze the learned structure before changing the partner rhythm and frequency labels. Score masking probabilities on held-out interventions with Brier score, then measure catches and call cost. A lookup table can memorize training pairs. The equality relation predicts what happens when both bats switch to the same previously unseen label.
4. **Try to falsify the discovery claim.** Include timing-only worlds and worlds with different masking rates but the same structure. Count spurious new mechanisms there. If rate refitting matches the edited model on new interventions, or relabeling erases its advantage, the proposed discovery has failed this test.

Bayesian evidence can score a proposed edit, active sensing can choose between its predictions and the incumbent's, and MBAM can ask whether a fitted term can be removed with little predictive loss. The empirical question is whether this cycle recovers a transferable relationship often enough to justify the cost of proposing and testing it.
