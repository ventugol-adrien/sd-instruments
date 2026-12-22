from argparse import ArgumentParser
from pathlib import Path

from sd_instruments import image


def score() -> None:
    parser = ArgumentParser(description="Score one image")
    commands = parser.add_subparsers(required=True)
    for cls in image.SCORERS:
        command = commands.add_parser(cls.command, help=cls.__doc__)
        command.add_argument("image", type=Path)
        command.set_defaults(scorer=cls)
    args = parser.parse_args()

    try:
        scorer = args.scorer()
        value = scorer.score(args.image)
        print(args.image.name)
        scorer.display_score(value)
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))


def _candidates(*, ranked: bool) -> None:
    parser = ArgumentParser(description="Rank images by similarity" if ranked else "Compare images")
    commands = parser.add_subparsers(required=True)
    for cls in image.COMPARATORS:
        if cls.scorer_type is None:
            raise TypeError(f"{cls.__name__} must declare a scorer_type")
        command = commands.add_parser(cls.scorer_type.command, help=cls.__doc__)
        command.add_argument("reference", type=Path)
        command.add_argument("candidates", type=Path, nargs="+")
        command.set_defaults(comparator=cls)
    args = parser.parse_args()
    try:
        comparator = args.comparator()
        evaluate = comparator.rank if ranked else comparator.compare
        results = evaluate(args.reference, *args.candidates)
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Reference: {args.reference}")
    if ranked:
        comparator.display_ranking(results)
    else:
        comparator.display_comparison(results)


def compare() -> None:
    _candidates(ranked=False)


def rank() -> None:
    _candidates(ranked=True)