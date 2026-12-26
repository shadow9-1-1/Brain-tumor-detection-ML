"""Classify a local, de-identified MRI slice with a locally trained pipeline."""

import argparse
from pathlib import Path

import joblib

from features import CACHE, extract
from models import MODELS


def predict(path, names):
    features = extract(path).reshape(1, -1)
    for name in names:
        artifact = CACHE.parent / f"{name}.joblib"
        if not artifact.is_file():
            raise FileNotFoundError(f"Run python train.py --model {name} first.")
        model = joblib.load(artifact)
        label = model.predict(features)[0]
        scores = model.predict_proba(features)[0]
        yield name, label, dict(zip(model.classes_, scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a JPEG or PNG slice")
    parser.add_argument("--model", choices=[*MODELS, "all"], default="all")
    args = parser.parse_args()
    print("Coursework only. These scores are not clinical risk estimates.")
    try:
        for name, label, scores in predict(args.image, MODELS if args.model == "all" else [args.model]):
            values = "  ".join(f"{key}={value:.3f}" for key, value in scores.items())
            print(f"{name:>8}  {label:<12}  {values}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
