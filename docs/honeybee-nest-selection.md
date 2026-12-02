# 3. Honeybees · Collective inference and continual criticism

A scout on a random search finds site A on 86% of trips and site C on only 2%. A has quality 0.50 and C has quality 0.95. Site B accounts for the remaining 12% of searches and has quality 0.70. Only the simulator knows the true qualities. A colony selects the first site to attract commitments from at least 55% of its scouts. The scouts keep acting after that first decision so the same run can measure later learning and adaptation.

## Run or replay the experiment

From the project root, with the analysis dependencies installed, these commands reproduce the saved study, replay a matched seed, and run a separate environmental change experiment.

```powershell
.\.venv\Scripts\python.exe -m game_of_inference bee-study
.\.venv\Scripts\python.exe -m game_of_inference bee-study --watch --strengths 1.5
.\.venv\Scripts\python.exe -m game_of_inference bee-study --change-tick 46 --strengths 0 0.45 1.5 --output-dir results/bee-change
```

The defaults are 120 scouts, 90 ticks, and 32 matched seeds beginning at 1501. Use `--bees`, `--steps`, `--seed`, and `--replicates` to change them. The replay shows the four communicating policies on the first seed and uses the first requested active weight. The dashed vertical line in a change run marks the first tick with A and C's qualities exchanged. Scouts learn about the change through their usual observations.

## What happened across the 32 seeds?

| Communicating policy | First quorum at the best site | Mean ticks to first quorum | Mean trips over 90 ticks |
| --- | ---: | ---: | ---: |
| Local rule | 6/32 | 13.0 | 870 |
| Bayesian | 6/32 | 12.0 | 1,381 |
| Active, weight 0.45 | 5/32 | 8.1 | 1,789 |
| Active, weight 1.5 | 23/32 | 24.5 | 2,773 |
| Bayesian value of information | 5/32 | 10.4 | 1,433 |

At weight 0.45, active scouts learned more about site quality by the end of the trial, but often committed early to A. Raising the weight to 1.5 gave more scouts time to discover C before quorum. At that weight, solitary scouts with exactly the same trips chose C on 0/32 seeds. Their average end-of-trial individual belief RMSE was 0.219, compared with 0.063 for communicating scouts. These are exploratory comparisons in a synthetic landscape. The sweep does not locate a bifurcation or an optimal weight. [Quorum counts](../results/bee-study/summary.csv) · [Matched outcomes, costs and errors](../results/bee-study/per_seed.csv)

![Commitment and mean uncertainty by site, tick and policy across 32 communicating swarms](../results/bee-study/nest_selection.png)

## What an individual scout can use

One tick buys one round trip or one hive action. A search yields a random cavity. An inspection revisits a privately known location. A scout can commit to a known site, abandon its commitment, dance, listen, or rest. Each bee encounters six randomly sampled peers per tick and can hear the first available dancer. A dance advertises the committed location and offers the dancer's latest firsthand reading there. A listener can learn the location as well as the reading. It tracks the source, site, and observation tick, so a repeated dance cannot add the same evidence twice. Dances and choices use the previous tick's state. Recruitment and abandonment can change a quorum without any scout seeing a colony vote count.

A direct reading has Gaussian noise with standard deviation 0.20. Each planner starts with an independent Gaussian prior of mean 0.55 and variance 0.09 per site. A reading with precision `w` adds `w` to posterior precision and `w × reading` to the precision-weighted sum. Each tick retains 98% of evidence above the prior. Delayed reports are discounted from their original measurement tick. The linear Gaussian observation model allows individual readings outside the range of the three true qualities.

| Policy | How it chooses |
| --- | --- |
| Local rule | Searches at a fixed propensity and uses its latest site reading to commit, dance, or abandon. |
| Bayesian | Samples actions according to expected quality, travel cost, and the payoff for recruiting or committing. |
| Active | Uses the same Bayesian scores plus `λ × ½ log(1 + variance × reading precision)` for expected information. A search averages this bonus over possible encounters. |
| Bayesian value of information | Values a sample by its expected improvement in the best posterior-mean nest payoff after one reading, given the other available sites and the prior outside option. |

Choices use a softmax with inverse temperature 8. A trip carries a 0.12 utility penalty. Energy accounting assigns one unit per trip and 0.1 per hive action. These units and policy payoffs are illustrative. All policies share seeded potential contacts, choice noise, search encounters, and site readings. Setting the active weight to zero reproduces the Bayesian trajectory exactly. For each communicating run, a second colony gets the same per-bee flight schedule. Each solitary scout selects its own destinations from private knowledge and takes private hive actions between trips.

## Reading the outputs

- `summary.csv` counts best-site decisions, incorrect decisions, and runs without quorum separately. Mean decision time includes runs that reached quorum.
- `per_seed.csv` records the chosen site's true quality, first crossing, energy at quorum and at the phase end, observations, and errors. Individual belief RMSE averages squared errors across scouts and sites before taking the root. Colony-mean RMSE compares the mean estimate for each site with its true quality. Recovery is measured for colonies at quorum on the old best site immediately before a change. One tick means the colony reached the new best site's quorum on the first changed tick. Empty fields indicate an unavailable outcome.
- `per_tick.csv.gz` tracks commitment, variance, visits, reports, independent discoveries, and action counts. A discovery is a scout's first encounter by search with a site it had yet to learn about. For the local rule, the variance trace is the Gaussian variance an observer would infer from its evidence. The local scout acts on its latest cue.
- `per_bee.csv.gz` gives each scout's action counts across the run, so specialization can be measured from the distribution of trips, dances, and listening across individuals.

## Can a population model explain the trajectories?

The conventional model fits per-site discovery, recruitment and abandonment rates plus shared cross-inhibition. Write `x_j` for the committed fraction at site j and `x_0` for the uncommitted fraction. The extended model also tracks `u_j`, the population's mean private variance in units of the prior variance. These effective rates describe changes in population fractions. The simulation itself makes individual decisions. [Pais et al., *A Mechanism for Value-Sensitive Decision-Making*](https://doi.org/10.1371/journal.pone.0073216)

```text
v_j   = u_j / (K + u_j)
dx_j/dt = (d_j + h v_j) x_0 + r_j x_0 x_j - a_j x_j - c x_j Σ(k ≠ j) x_k
du_j/dt = ω - k v_j u_j²
```

The conventional fit uses the commitment equation with `h = 0`. The extended model absorbs the maximum investigation rate into `h` and `k`, because only their products with that maximum enter the equations. It fits nonnegative coefficients to one-tick changes in the mean training trajectory. The default split fits 24 seeds and scores free-running ODE trajectories on eight other seeds, starting from each observed phase's initial state.

The reduction tests one model boundary. When the fitted half-saturation reaches its search limit, it refits the corresponding constant or linear response. For an interior fit it follows the weakest geodesic of the fitted rate predictions in both directions and refits a boundary it reaches. The report records the boundary and held-out error. This uses the manifold boundary approximation method on rate predictions. [Transtrum and Qiu, *Model Reduction by Manifold Boundaries*](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.113.098701)

In the saved stable trials, the extended fits assigned zero to the coupling from uncertainty to commitment. At active weight 1.5, both models had held-out commitment RMSE of 0.119 in population-fraction units. The sweep shows that the individual information weight affected quorum outcomes, while this particular population equation gained no predictive accuracy from adding mean uncertainty. [Parameters, seed split and held-out errors](../results/bee-study/fits.json)

## Does communication change the benefit of information seeking?

**Yes, in this landscape, even at equal energy and a common deadline.** In 32 fresh seeds, 15 high-weight colonies chose C with full dance reception and a fixed flight schedule. Six zero-weight Bayesian colonies succeeded under the same schedule. With reception disabled, neither weight selected C. This gives a paired interaction of **+28.1 percentage points** at tick 90 (95% seed-bootstrap interval +9.4 to +46.9). [Seed-level outcomes](../results/bee-sweep/per_seed.csv) · [Paired interactions](../results/bee-sweep/interactions.csv)

| Flights | Deadline | Best at zero weight, full reception | Best at weight 1.5, full reception | Interaction in percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Free | 30 | 2/32 | 9/32 | +21.9 (+9.4 to +37.5) |
| Free | 90 | 8/32 | 24/32 | +50.0 (+31.2 to +68.8) |
| Equal energy | 30 | 0/32 | 6/32 | +18.8 (+6.2 to +34.4) |
| Equal energy | 90 | 6/32 | 15/32 | +28.1 (+9.4 to +46.9) |

The sweep varies the probability that each of six potential peer encounters transmits a dance on that tick. At zero reception, a scout can still spend a tick dancing. At full reception, the free-flight arm reproduces the original social policy. In the fixed arm, a separate random schedule assigns exactly 30 of 120 scouts to fly each tick. Every condition shares the same scout assignments within a seed and spends exactly 1,170 energy units by tick 30 and 3,510 by tick 90. Scouts still choose their destinations and hive actions. Thus fixing energy also removes the ability to choose *when* to fly.

The interaction measures how much increasing λ from 0 to 1.5 changes success at full reception, minus the same change at zero reception. Each seed supplies all four outcomes. The intervals resample these matched sets 10,000 times. Wrong decisions and missing quorums both count as failures. For example, at weight 1.5 with full reception and free flights, eight colonies chose a wrong site and fifteen were undecided at tick 30. All fifteen subsequently selected C by tick 90. The cell summaries include both counts and Wilson intervals for individual success rates. [Cell summaries](../results/bee-sweep/summary.csv)

![Measured best-site quorum rates for five information weights and five contact probabilities, at two deadlines and two flight budgets](../results/bee-sweep/accuracy.png)

At equal energy and full reception, both λ = 0.45 and λ = 1.5 selected C in 15/32 trials by tick 90. Intermediate weights scored 13/32 and 11/32. The evidence supports an interaction at the tested endpoints. The response across the grid leaves the location and existence of a sharp threshold open.

### Does it help to keep investigating after the first reports?

Here *criticism* means obtaining evidence that could overturn a preferred site. A new inspection can do that. Hearing the same reading from the same dancer twice adds no evidence. To distinguish early curiosity from continued investigation, two colonies share the same seed and use λ = 1.5 through tick 10. One keeps that weight. The other switches to zero on tick 11, retaining what its scouts know and allowing travel, listening, dancing and changes of commitment under the usual Bayesian payoffs.

| Full dance reception, 32 matched seeds | Bonus throughout | Bonus only through tick 10 |
| --- | ---: | ---: |
| Best site chosen by tick 90, freely chosen flights | 24/32 | 16/32 |
| Best site chosen by tick 90, identical flight schedules | 15/32 | 11/32 |
| Final individual belief RMSE, identical flight schedules | 0.062 | 0.076 |

In the fixed-flight comparison, four seeds changed from failure to success when the bonus continued, and none changed in the opposite direction. Both arms spent exactly 3,510 energy units. This is a small paired comparison at one cutoff. It tests continuing to value information across the available actions, including listening and choosing which cavity to revisit. [Paired continuation trials](../results/bee-sweep/continued_exploration.csv)

### Does tracking the spread of knowledge improve the population forecast?

For every site and tick, the sweep records committed fraction `x`, aware fraction `z`, mean quality estimate `m`, mean private variance `u`, and between-scout variance of quality estimates `D`. Unaware scouts contribute their prior to the means. A scout becomes aware only through a direct discovery or a first report about that site. The outcome CSV counts those two routes to C separately. [Individual colony trajectories](../results/bee-sweep/trajectories.npz)

At λ = 1.5 under equal energy, an average of 5.7 scouts independently discovered C by tick 30 with full reception, and another 111.9 first learned of it from a dance. With reception disabled, 11.4 scouts independently discovered C. Communication lifted awareness of the best site from about 10% to 98%, even though fewer scouts had to find it themselves. [Discovery and transmission counts by seed](../results/bee-sweep/per_seed.csv)

Each ODE uses one set of coefficients across the free-flight Bayesian/active grid. The awareness equation uses independent discovery proportional to site accessibility and social discovery proportional to the chance of encountering a committed scout. With accessibility `A_j`, `L = λ/(1+λ)`, and `E_j = 1 − (1 − p x_j)^6`, its form is

```text
dz_j/dt = (1 − z_j) [A_j ((1 − L) d_low + L d_high) + b E_j].
```

Awareness limits recruitment to scouts who can identify the site. The five-state model also allows estimated quality, uncertainty and disagreement to affect joining or leaving. Its moment equations approximate how noisy private samples, reports and forgetting change beliefs. The modeled environment supplies the three site qualities when predicting belief moments. All fits use one-tick changes of **individual training colonies**. Forecasts then evolve freely from the common prior, with no observed intermediate states supplied. The fixed-flight runs and the local and value-of-information controls serve as behavioral comparisons.

| Population model | Commitment RMSE on eight new seeds, trained cells | Commitment RMSE on the same seeds, four withheld grid cells |
| --- | ---: | ---: |
| Commitment alone | 0.146 | 0.170 |
| Commitment and mean uncertainty | 0.146 | 0.170 |
| Commitment and awareness | 0.163 | 0.193 |
| All five states | 0.162 | 0.193 |
| Five states after one model-boundary reduction | 0.162 | 0.193 |

The extra states **did not improve held-out commitment predictions**. The five-state fit assigned zero to both direct disagreement effects on commitment. The rate equations are linear in their coefficients at the observed training states, so the weakest geodesic of rate predictions is a straight line in relative-rate coordinates. Its first boundary removed the revisit term in the mean-quality equation. Refitting changed withheld-cell commitment RMSE from 0.19313 to 0.19318. This is a local identifiability check for this parameterization. The behavioral contrast provides stronger evidence for the value of communication than the fitted coefficients provide for a particular transmission mechanism. [Equations, fit and reduction code](../src/game_of_inference/bee_knowledge_fit.py) · [Coefficients, sensitivity spectrum and all held-out errors](../results/bee-sweep/fits.json)

### Reproduce the sweep

```powershell
.\.venv\Scripts\python.exe -m game_of_inference bee-sweep
```

The defaults use seeds 2501–2532, five weights, five reception probabilities, two budgets and two deadlines. The local and value-of-information policies run at every connectivity and budget. The first 24 seeds train the ODEs on 21 cells. The four withheld combinations cross λ in {0.45, 1.2} with p in {0.25, 0.75}. The archive names its axes through the arrays `budgets`, `policies` / `strengths` / `connectivity` (parallel condition labels), `seeds`, `ticks`, `states`, and `sites`. Tick zero contains the initial state. Use `bee-sweep --help` to change the grid, flight fraction, deadlines or output directory.
