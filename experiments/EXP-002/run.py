"""Entry point for the frozen EXP-002 capability."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from genesis.baseline_learning import main

if __name__ == '__main__':
    main()
