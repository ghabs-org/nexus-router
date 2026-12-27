"""The nightly job trains once per batch of new feedback, and refits the weights every night."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "nightly_retrain_classifier.sh"
# Stands in for the training Python: logs each step, reports $SAMPLES, and blocks every candidate.
PYTHON = """#!/bin/bash
case "$1" in
  -c) [[ "$2" == *total_verified* ]] && echo "$SAMPLES"; exit 0 ;;
  *export_classifier_training_data.py) echo '{}' > "$NEXUS_ROUTER_STATE_ROOT/artifacts/router-classifier/data/split_summary.json" ;;
  *eval_router_classifier.py) echo eval >> "$STEPS"; exit 2 ;;
esac
basename "$1" .py >> "$STEPS"
"""


@pytest.fixture
def night(tmp_path):
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(PYTHON)
    python.chmod(0o755)
    steps = tmp_path / "steps"

    def run(samples):
        steps.write_text("")
        done = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, env={
            **os.environ, "NEXUS_ROUTER_CLASSIFIER_BUILD_VENV": str(tmp_path / "venv"), "NEXUS_ROUTER_STATE_ROOT": str(tmp_path / "state"),
            "SAMPLES": str(samples), "STEPS": str(steps)})
        assert done.returncode == 0, done.stdout + done.stderr
        ran = steps.read_text().split()
        assert "fit_scoring_weights" in ran and "feedback_calibration_report" in ran
        if "train_router_classifier" in ran:  # the gate must judge the model that would run
            assert ran.index("export_router_classifier_onnx") < ran.index("compact_router_classifier") < ran.index("eval")
            return True
        return False
    return run


def test_a_blocked_model_is_not_trained_again_on_the_same_feedback(night):
    assert night(722)
    assert not night(722)
    assert not night(736)
    assert night(737)
    assert not night(740)
