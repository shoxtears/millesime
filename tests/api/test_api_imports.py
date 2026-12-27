import subprocess
import sys

HEAVY = "torch", "sentence_transformers", "anthropic"


def test_reading_an_outcome_and_a_date_loads_no_model_library():
    code = (
        "import sys\n"
        "import millesime.agent.outcome, millesime.dates.parser\n"
        f"print([m for m in {HEAVY!r} if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert done.stdout.strip() == "[]"
