# From mimicry to collective inference

A prey animal sees its neighbor run east. Copying the turn takes little information. Choosing a safe route for itself takes more. Was there food to the east, or a predator to the west? This project starts with that distinction and asks two further questions. When is it worth acting to find out? How can one animal's discovery change what an entire group knows?

David Deutsch distinguishes copying visible behavior from reconstructing the knowledge that produced it. The three simulations give that idea a limited experimental form. Each controller receives its model of the world in advance. The proposed fourth experiment asks what happens when the model itself is wrong. [Deutsch on imitation](https://www.thebeginningofinfinity.com/book/glossary/)

## 1. Predator–prey · Infer the cause of a neighbor's movement

The mimic copies a witnessed step when it lacks a direct threat cue. The Bayesian prey uses the same step and the grass at its endpoints to update the probability of a predator behind the mover. It can then choose a different escape route or keep feeding. Across 32 matched seeds, copying cost **108.55 safe meals per 1,000 prey-ticks** when a social cue diverted an animal from food. Bayesian inference reduced that to **0.36**. The copying population still ate more meals overall. [Prey experiment and counterfactual meal definition](docs/predator-prey.md)

## 2. Bats · Choose when to get evidence

The prey receive a cue. A bat can *produce* one by calling. Both planners use the same belief update for a moving target. The Bayesian planner calls for the expected improvement in its next catch. The active planner also values learning the target's current location. Across 32 matched sessions, active sensing tracked the hidden side more accurately (**Brier score 0.128 vs 0.178**, lower is better). It used 17.5 calls per bat per second against 5.5, and caught 86.4% of targets against 87.5%. [Bat experiment and paired tracking scores](docs/bats.md)

## 3. Honeybees · Keep a collective decision open to criticism

Dance reports let a discovery travel far beyond the scout that made it. They can also recruit a majority to the first adequate cavity. Scouts can challenge that early consensus by visiting alternatives and revising their commitments. With the same flights and full dance reception, **15/32** colonies chose the best site by tick 90 when they valued information throughout, **11/32** when the bonus ended at tick 10, and **6/32** with zero bonus throughout. With reception disabled, neither the continuous nor the zero-weight policy chose the best site. [Hive experiment and connectivity sweep](docs/honeybee-nest-selection.md)

## 4. Structural model discovery · Proposed

A bat that mistimes a call can revise its estimate or call again. What if two simultaneous calls interfere only on the same frequency, and its model has no such relationship? The next step is to let an agent propose a change, choose a test that could disprove it, then predict an unfamiliar situation with the revised model. [Three candidate experiments and a transfer test](docs/structural-model-discovery.md)

## Run the experiments

From the project root in PowerShell, install the package with Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[gui,analysis,test]"
.\.venv\Scripts\python.exe -m game_of_inference prey-study
.\.venv\Scripts\python.exe -m game_of_inference bat-study
.\.venv\Scripts\python.exe -m game_of_inference bee-study
.\.venv\Scripts\python.exe -m game_of_inference bee-sweep
.\.venv\Scripts\python.exe -m pytest -q
```

Add `--watch` to any of the three `*-study` commands to replay a seed. In the prey and bat viewers, **P** opens the saved model graph. **C** cycles bat controllers at the same point in a recording. To refit the 100 ms interference forecast from the saved timestamps, run `python -m game_of_inference bat-forecast` in the virtual environment.
