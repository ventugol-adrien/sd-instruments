from argparse import ArgumentParser
from pathlib import Path


def main() -> None:
    parser = ArgumentParser(prog="sd-instruments")
    commands = parser.add_subparsers(required=True)
    score = commands.add_parser("score", help="Measure image detail and contrast")
    score.add_argument("image", type=Path)
    args = parser.parse_args()

    from sd_instruments.image import DetailScorer

    try:
        metrics = DetailScorer().score(args.image)
    except (OSError, ValueError) as exc:
        score.error(str(exc))

    print(args.image.name)
    print(f"{'Metric':<22}  {'Value':>10}")
    print("-" * 34)
    for label, value in (
        ("Edge strength", metrics.edge_strength),
        ("Laplacian variance", metrics.laplacian_variance),
        ("Fine-scale variation", metrics.fine_scale_variation),
        ("Contrast", metrics.contrast),
    ):
        print(f"{label:<22}  {value:>10,.2f}")