"""Run the matched active-inference experiments."""

import argparse
from pathlib import Path

from .predator_prey import Config
from .prey_signals import CUE_LABELS, CUE_RESULTS


def common_options(parser, steps_help="ticks per trial"):
    for flag, help_text in (("seed", "first matched seed"), ("steps", steps_help),
                            ("replicates", "number of matched seeds")):
        parser.add_argument(f"--{flag}", type=int, default=argparse.SUPPRESS, help=help_text)
    parser.add_argument("--output-dir", type=Path, default=argparse.SUPPRESS)


def prey_options(parser):
    parser.add_argument("--size", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--prey", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--predators", type=int, default=argparse.SUPPRESS)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Three experiments in hidden-state inference, active sensing and collective learning.")
    common_options(parser)
    prey_options(parser)
    parser.add_argument("--headless", action="store_true", help="run the predator-prey study without its viewer")
    commands = parser.add_subparsers(dest="command")
    prey = commands.add_parser("prey-study", help="compare mimicry with inference about hidden predators")
    common_options(prey)
    prey_options(prey)
    prey.add_argument("--watch", action="store_true", help="open the side-by-side simulation")
    bat = commands.add_parser("bat-study", help="compare target tracking and catches under active and payoff-driven sensing")
    common_options(bat, steps_help="10 ms ticks per session")
    bat.add_argument("--watch", action="store_true", help="replay a matched pair of bats")
    bat_forecast = commands.add_parser("bat-forecast", help="fit 100 ms interference forecasts from saved call timestamps")
    bat_forecast.add_argument("--data-dir", type=Path, default=Path("results/bat-study"),
                              help="bat-study directory with calls.csv.gz and fits.json")
    bee = commands.add_parser("bee-study", help="compare honeybee nest selection under uncertain site quality")
    common_options(bee)
    bee.add_argument("--bees", type=int, default=120)
    bee.add_argument("--strengths", type=float, nargs="+", default=[.45, 1.5], help="active information-gain weights")
    bee.add_argument("--change-tick", type=int, help="first tick with the qualities of A and C exchanged")
    bee.add_argument("--watch", action="store_true", help="replay the first matched seed and information weight")
    sweep = commands.add_parser("bee-sweep", help="measure how information seeking interacts with dance connectivity")
    common_options(sweep)
    sweep.add_argument("--bees", type=int, default=120)
    sweep.add_argument("--strengths", type=float, nargs="+", help="include zero for the Bayesian baseline")
    sweep.add_argument("--connectivity", type=float, nargs="+", help="reception probability per peer encounter")
    sweep.add_argument("--flight-fraction", type=float, default=.25, help="fraction flying each fixed-budget tick")
    sweep.add_argument("--deadlines", type=int, nargs="+", help="score the first quorum by each deadline")
    args = parser.parse_args(argv)
    seed = getattr(args, "seed", 501)
    steps = getattr(args, "steps", 150)
    replicates = getattr(args, "replicates", 32)
    directory = getattr(args, "output_dir", Path(CUE_RESULTS))
    try:
        if args.command == "bee-sweep":
            from .bee_sweep import CONNECTIVITY, STRENGTHS, run
            directory = getattr(args, "output_dir", Path("results/bee-sweep"))
            run(getattr(args, "seed", 2501), replicates, getattr(args, "steps", 90), args.bees,
                args.strengths or STRENGTHS, args.connectivity or CONNECTIVITY,
                args.flight_fraction, args.deadlines, directory)
        elif args.command == "bee-study":
            from .bee_study import run, watch
            seed = getattr(args, "seed", 1501)
            steps = getattr(args, "steps", 90)
            directory = getattr(args, "output_dir", Path("results/bee-study"))
            if args.watch:
                watch(seed, steps, args.bees, args.strengths[0], args.change_tick)
                return
            run(seed, replicates, steps, args.bees, args.strengths, args.change_tick, directory)
        elif args.command in ("bat-study", "bat-forecast"):
            from .bats import STEPS
            if args.command == "bat-study":
                seed = getattr(args, "seed", 1101)
                steps = getattr(args, "steps", STEPS)
                directory = getattr(args, "output_dir", Path("results/bat-study"))
                if args.watch:
                    from .bat_viewer import watch
                    watch(seed, steps, directory)
                    return
                from .bat_study import run_study
                report = run_study(seed, replicates, steps, directory)
                effect = report["tracking_brier_active_minus_bayesian"]
                print(f"Target tracking Brier, active minus Bayesian: {effect['mean']:+.4f} "
                      f"(95% paired interval {effect['low']:+.4f} to {effect['high']:+.4f})")
                for policy, result in report["fits"].items():
                    print(f"{policy:9}  Held-out masked calls {result['held_out']['masked_fraction']:.1%}"
                          f"  |  forecast {result['pair_forecast']['masked_fraction']:.1%}")
            else:
                directory = args.data_dir
            from .bat_forecast import run_forecast
            scores = run_forecast(directory)
            print("100 ms held-out Brier score (lower is better)")
            print("Policy       Base rate   Own rhythm   Joint rhythm")
            for policy, row in scores["policies"].items():
                print(f"{policy:9}    {row['rate_brier']:.4f}       {row['own_brier']:.4f}         {row['joint_brier']:.4f}")
        else:
            config = Config(seed=seed, size=getattr(args, "size", Config.size), prey=getattr(args, "prey", Config.prey),
                            predators=getattr(args, "predators", Config.predators))
            interactive = args.command is None and not (args.headless or hasattr(args, "steps") or hasattr(args, "replicates"))
            if interactive or getattr(args, "watch", False):
                from .viewer import launch
                launch(config, comparison_directory=directory)
                return
            from .prey_study import run_study
            report = run_study(config, replicates, steps, directory)
            print(f"{'Prey controller':24} {'Meals/1000 prey-ticks':>22} {'Changed moves':>14} {'Missed safe meals':>19}")
            for cue, counts in report["feeding"].items():
                rate = f"{1000 * counts['meals'] / counts['prey_ticks']:.2f}" if counts['prey_ticks'] else "n/a"
                print(f"{CUE_LABELS[cue]:24} {rate:>22} {counts['changed_moves']:14,d} {counts['missed_safe_meals']:19,d}")
        print(f"Saved results in {directory}")
    except ModuleNotFoundError as exc:
        if exc.name not in ("scipy", "matplotlib", "pygame"):
            raise
        extra = "gui" if exc.name == "pygame" else "analysis"
        parser.error(f'install support with pip install -e ".[{extra}]"')
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
