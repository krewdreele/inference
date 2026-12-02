# 2. Bats · From Bayesian updating to active sensing

Two perched bats track separate targets that periodically pass within reach. Each bat can call for a noisy measurement of which side its target occupies. A nearby call can mask the echo. The question is whether individual decisions about when to gather evidence produce a measurable rhythm across the pair. Recordings of free-flying bats motivated the timing question. The targets, interception task, and acoustic channel here are simplified experimental choices. [Chiu, Xian & Moss, *Flying in silence*](https://pmc.ncbi.nlm.nih.gov/articles/PMC2529029/)

```powershell
.\.venv\Scripts\python.exe -m game_of_inference bat-study --watch
.\.venv\Scripts\python.exe -m game_of_inference bat-study
```

To fit the 100 ms interference forecast directly from the saved call recordings, run the following command. The replay can display the fitted probability at every tick. Seed 1125 is the first held-out recording in the default study.

```powershell
.\.venv\Scripts\python.exe -m game_of_inference bat-forecast
.\.venv\Scripts\python.exe -m game_of_inference bat-study --watch --seed 1125
```

In the replay, a gold dot shows each target’s true side for the observer. The belief readout shows what the bat infers. C switches controllers at the same instant, Space pauses, Right advances 10 ms, R replays, and P displays the fitted acoustic model. The batch defaults to 32 matched 12-second sessions per policy. Use `--seed`, `--replicates`, `--steps` (10 ms ticks), and `--output-dir` to change the experiment.

## What a bat can learn

Each target independently switches between left and right with probability 0.035 per tick. Both bats choose whether to call simultaneously, then receive any clear echoes. A clear echo reports the correct side with probability 0.90. A call from the other bat in the current or previous tick masks the measurement. Both bats hear when their neighbor calls. Initial phases are independently drawn. Adaptive callers need 40–60 ms to recover from each pulse, with recovery times, echo draws, and calling costs matched across policies.

Opportunities to catch each target are independently spaced 200–460 ms apart after a randomized initial phase. The bats know when the next pass is due. On about half of passes, a perfect position cue will arrive 30 ms before interception. During the **pre-reveal window**, a sonar reading can reduce uncertainty now, but its positional information will be superseded before the catch. Both planners aim at the more probable side. The rule-based bat aims at the last side it observed.

| Controller | Why it calls |
| --- | --- |
| Deterministic rule | Calls every 80 ms from its assigned starting phase. Aims at the most recent clear echo or revealed side. A simultaneous perfect reveal takes precedence. Before its first cue, bat A aims left and bat B aims right. |
| Bayesian planner | Calls when the expected increase in probability of catching the next target exceeds the immediate cost. |
| Active inference | Uses the same decision with an additional preference for expected information gain about the target’s current side. |

Both adaptive controllers compare calling now with waiting, valuing a single extra sample and reevaluating every tick. Given a clear echo, its expected improvement in aim is the positive part of sensor accuracy minus current MAP accuracy, discounted by $(1-2\times0.035)^d$ for the remaining `d` ticks. A scheduled perfect reveal sets that improvement to zero. The epistemic term is the mutual information between target side and echo under the current belief. The active policy weights it at 0.35 catch units per nat. Both terms are multiplied by the estimated chance of a clear echo. After hearing a neighbor in the previous tick the bat knows the channel is occupied. Otherwise it estimates same-tick interference from its neighbor’s recent call rate. The cost ranges from 0.045 to 0.085 catch units per call. This is a one-sample planning approximation with a specified weight for information.

## What the matched sessions show

**Which bat knows where its target is between catches?** After each 10 ms tick, score the bat's probability that the target is on the right against the simulated target side (right = 1, left = 0). The mean squared difference is the target-tracking Brier score. It includes quiet ticks, masked calls, successful echoes and reveals. The score uses the simulator's hidden truth only for evaluation. Both planners have identical sensors and belief updates.

Across the original 32 matched sessions, rescoring the trajectories gave **0.128 for active sensing and 0.178 for Bayesian planning**. Lower is better. The paired active-minus-Bayesian difference was −0.050 (95% session-bootstrap interval −0.054 to −0.046). This measures what the bats learned about a moving target. The 100 ms forecast below measures an analyst's ability to predict interference from recorded calls. [Per-session tracking scores](../results/bat-study/per_seed.csv) · [Paired interval](../results/bat-study/fits.json)

| Policy | Calls per bat per second | Calls before a promised reveal | Targets caught | Masked calls, aligned / shifted |
| --- | ---: | ---: | ---: | ---: |
| Deterministic rule | 12.5 | 4,074 | 81.7% | 21.9% / 25.0% |
| Bayesian planner | 5.5 | 0 | 87.5% | 5.5% / 10.9% |
| Active inference | 17.5 | 5,851 | 86.4% | 15.2% / 35.0% |

Across matched seeds the active bats caught 4.65 percentage points more targets than the deterministic bats (95% paired bootstrap interval +2.29 to +6.94). Their catch rate was 1.12 points below the Bayesian planners' rate (interval −2.49 to +0.22 for active minus Bayesian). The explicit information term had a clear effect on calling before a promised reveal. The catch-rate comparison between the two planners is less conclusive. [Paired catch-rate differences](../results/bat-study/fits.json)

All three policies had the same 32,670 bat-ticks before promised reveals. For the timing control, circularly shift one bat’s recording against the other, preserving every inter-call interval on the circle. The table reports mean per-session masking at the recorded alignment and across all nonzero shifts. Masking includes a neighboring call in the previous tick as well as simultaneous calls. For active pairs, the timing advantage was 19.8 percentage points (95% paired bootstrap interval 18.7–20.8). Strictly simultaneous calls also fell, from 3.06 per second under shifts to 2.66 at the recorded alignment. This is partial coordination with frequent overlap. [Outcomes by session](../results/bat-study/per_seed.csv)

On independent acoustic channels the same active bats could measure at any time their pulse recovery allowed. Scoring their resulting call trains *as if* they shared a channel gave 37.3% potential masking at their recorded alignment and 37.9% after shifting. The timing advantage on the shared channel thus depends on the modeled cost of interference. [Independent-channel control](../results/bat-study/private_channels.csv)

To measure the consequence for a neighbor, repeat each active pair’s session with bat A’s epistemic term disabled only before promised reveals. Bat B keeps the same policy and both bats can respond to the changed history. With A’s extra calls enabled, B received 5,704 clear echoes and caught 1,023 of 1,180 targets. With those calls disabled, B received 6,405 clear echoes and caught 1,028. The mean paired change in B’s catch rate was −0.38 percentage points (95% interval −1.69 to +0.81). The loss of usable measurements was clearer than the effect on catches. [Matched partner outcomes](../results/bat-study/partner.csv)

## Fitting a model to the acoustic recording

From call timestamps alone, fit the probability that a bat will call in the next 10 ms given the elapsed time since its own last call and its neighbor’s last call. Own-call age is capped at 24 ticks. Neighbor-call age is grouped into 1, 2–4, 5–8, and 9 or more ticks. Sparse estimates shrink toward an own-history-only model. Fit each controller separately on complete sessions 1101–1124. Score timestamps from sessions 1125–1132, and independently generate 128 new pairs of call trains from each fitted model to forecast masking, simultaneous calls, and quiet windows. A quiet window is a full 200 ms in which at least one bat was silent throughout.

![Call timestamps in a held-out session and free-running forecasts for masking and silence](../results/bat-study/acoustic_fit.png)

For active pairs, the own-history model forecast 35.3% masked calls. Adding neighbor history brought the forecast to 14.4%, close to the observed 15.3% across held-out sessions. For the Bayesian planner, the paired model predicted 71.5% quiet windows and the observed fraction was 78.1%. The acoustic models describe simulated sessions and can be reproduced from the timestamp log using the session lengths and seed split in the fit file. [Call timestamps](../results/bat-study/calls.csv.gz) · [Fitted probabilities and forecasts](../results/bat-study/fits.json) · [Held-out observations and log losses](../results/bat-study/held_out.csv)

## Will either bat lose an echo in the next 100 ms?

At the start of each forecast window, count the ticks since each bat last called. Those two ages form the state of a fitted Markov chain. For each state, training timestamps give counts of four possible next events: silence, A calling, B calling, or both calling. The fit pools the two orderings of the bats and smooths sparse states with eight observations’ worth of weight from the earlier call-history model. Advancing the chain ten ticks gives the probability of at least one masked echo. A call just before the forecast starts can still mask the neighbor’s first echo inside the window.

The model is fitted separately for each controller from the saved event log. It uses the same 24 training and eight held-out seeds as the acoustic study. After 100 ms of initial history, each held-out session contributes 119 complete, nonoverlapping forecasts. The training-rate baseline gives every window the event frequency observed in training. The independent-rhythm baseline uses each bat’s time since its own last call and treats the two callers independently.

| Controller | Held-out windows with masking | Training-rate Brier | Independent-rhythm Brier | Joint-model Brier |
| --- | ---: | ---: | ---: | ---: |
| Deterministic rule | 25.0% | 0.1944 | <0.0001 | <0.0001 |
| Bayesian planner | 2.0% | 0.0197 | 0.0237 | 0.0181 |
| Active inference | 23.0% | 0.1771 | 0.3146 | 0.1692 |

The Brier score is the mean squared difference between a predicted probability and the observed outcome (0 or 1). Lower is better. For active-inference pairs, the improvement over the training rate was 0.0080 (95% interval 0.0029–0.0139, bootstrapping whole test sessions). In 479 windows assigned a risk between 10% and 20%, mean predicted risk was 16.3% and masking occurred in 17.7%. In 168 windows assigned 30%–40% risk, the corresponding figures were 35.5% and 35.1%. Only six windows received forecasts above 60%, so those probabilities are poorly tested.

![Held-out 100 ms forecasts and calibration by controller](../results/bat-study/interference_forecast.png)

Use `bat-forecast --data-dir PATH` for another saved study. The command reads session lengths and split membership from `fits.json` and fits the transitions from `calls.csv.gz`. The model archive stores one transition table per controller, indexed by the two call ages (capped at 24 ticks) and the four next events in the order given above. [Fitted model](../results/bat-study/interference_model.npz) · [Scored forecast windows](../results/bat-study/interference_windows.csv.gz) · [Scores, paired intervals and calibration counts](../results/bat-study/interference_scores.json)
