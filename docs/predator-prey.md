# 1. Predator–prey · From mimicry to hidden-state inference

A prey animal sees a neighbor leave a patch. The neighbor could be moving toward ripe grass or away from a predator. Three controllers make this decision in matched worlds. Each world starts with the same 48 prey, eight predators, energy reserves, and grass on a periodic 16-by-16 grid. Predators follow the same deterministic hunting rule in every world. Grazing, capture, starvation, reproduction and tie-breaking are shared.

| Prey controller | Decision rule |
| --- | --- |
| Deterministic reflex | Scores ripe grass and immediate predator sightings or directional cues. In the absence of a direct threat cue it copies the nearest eligible neighbor's witnessed step. It uses no predator-probability map to choose its move. |
| Bayesian planner | Updates a private map of predator occupancy from direct sightings, directional cues and witnessed movement. Chooses the move with the highest expected food and safety payoff. |
| Active inference | Uses the same evidence, posterior and food/safety preferences. Also values what it expects to learn by directly observing five tiles from its new position. |

For both planners, a step toward ripe grass provides weaker evidence of danger behind the mover than a step away from ripe grass. Ordinary movement odds are `exp(1.5 × grass gain) / 3`. A predator behind the mover multiplies those odds by `exp(2.5)`. The observer updates its prior odds using the resulting likelihood ratio. A social cue is available only when the observer has no direct predator cue, saw both endpoints within three steps on the previous tick, and can still see the mover. Each planner scores a ripe destination at 1.1 and penalizes predicted danger within hunting reach by 4. The active controller adds the summed binary entropy of the five future directly observed tiles, its expected information gain under the independent-site model.

Consider two eastward steps observed with the same 10% prior probability of a predator west of the mover. If the mover leaves bare ground for ripe grass, the modeled posterior is 15%. If it leaves ripe grass for bare ground, the posterior is 43%. The copying reflex takes the same heading in both cases. The planner uses the updated risk together with the food and escape routes available at its own position. These percentages follow from the specified movement likelihood. [Movement update](../src/game_of_inference/prey_signals.py)

## Run the comparison

```powershell
.\.venv\Scripts\python.exe -m game_of_inference prey-study --watch
.\.venv\Scripts\python.exe -m game_of_inference prey-study
```

Space runs or pauses, Right steps, R replays the seed, and P opens the saved phase portraits. Green tiles have ripe grass, teal circles are prey, and orange triangles are predators. Gold trails mark responses linked to a prey animal that had a personal predator cue. The batch defaults to 150 ticks and 32 matched seeds starting at 501. Use `--seed`, `--replicates`, `--steps`, or `--output-dir` to run another batch.

## Feeding outcomes

| Outcome across seeds 501-532 | Deterministic reflex | Bayesian planner | Active inference |
| --- | ---: | ---: | ---: |
| Moves changed by the social cue | 130,629 | 784 | 571 |
| Confirmed missed safe meals | 44,768 | 154 | 28 |
| Missed safe meals per 1,000 prey-ticks | 108.55 | 0.36 | 0.06 |
| Captures per 1,000 prey-ticks | 37.32 | 30.35 | 34.04 |
| Meals eaten per 1,000 prey-ticks | 240.42 | 225.08 | 230.62 |

A missed safe meal has a specific alternative. On that tick the prey would have chosen a ripe, unclaimed tile using private evidence. The social cue changed its destination and it went unfed. Its starting tile and both possible destinations were outside every ready hunter's reach after movement. The comparison holds other animals' moves fixed and retains the focal prey's earlier information.

The deterministic prey missed the most safe meals after reacting to social cues and also ate the most meals per prey-tick overall. After the matched start, the populations encounter different opportunities to feed. Averaging the within-seed differences, active inference gained 5.53 meals per 1,000 prey-ticks over Bayesian planning (95% paired bootstrap interval +3.45 to +7.68). It took 9.72 fewer meals per 1,000 prey-ticks than the reflex (7.48 to 11.85 fewer). [Per-seed counts](../results/prey-study/per_seed.csv) · [Per-tick counts](../results/prey-study/per_tick.csv.gz) · [Paired effects and fits](../results/prey-study/fits.json)

## Population dynamics

The three phase portraits plot prey on the horizontal axis and predators on the vertical axis. The open circle marks the common starting populations. The thin blue path is the held-out simulation (seed 532), and the dark curve is the fitted population model trained on seeds 501-531. All three fitted models have a stable spiral. The fitted coexistence points are 41.3 prey and 43.4 predators for the reflex, 63.2 and 32.0 for Bayesian planning, and 56.2 and 39.8 for active inference. On this held-out seed the mean trajectory from the training seeds gave smaller population forecast errors than the fitted ODE for all three policies. [Fitted rates and errors](../results/prey-study/fits.json)

![Observed and fitted population trajectories for the three prey policies](../results/prey-study/phase_portraits.png)
