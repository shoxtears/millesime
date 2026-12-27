import sys
from pathlib import Path

# The synthetic runs are made with the fakes of the agent tests.
sys.path.insert(0, str(Path(__file__).parents[1] / "agent"))
