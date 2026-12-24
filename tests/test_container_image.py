"""The router image holds what the running router needs, and nothing for training."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINING = {"torch", "transformers", "datasets", "accelerate"}


def packages(name):
    lines = (ROOT / name).read_text().splitlines()
    return {re.split(r"[<>=\[]", line)[0] for line in lines if line and not line.startswith(("#", "-"))}


def test_training_packages_stay_out_of_the_router_image():
    assert "requirements.txt" in (ROOT / "Dockerfile").read_text()
    assert packages("requirements.txt").isdisjoint(TRAINING)


def test_the_training_environment_still_gets_them():
    assert packages("requirements-train.txt") == TRAINING
    assert "-r requirements.txt" in (ROOT / "requirements-train.txt").read_text().splitlines()
    assert "requirements-train.txt" in (ROOT / "scripts" / "setup-classifier-build-venv.sh").read_text()
