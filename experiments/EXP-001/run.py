"""Entry point; behavior lives in genesis.memory_experiment."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genesis.memory_experiment import main

if __name__ == "__main__":
    main()
