"""``python -m portfolio_sim`` — see :mod:`portfolio_sim.cli`."""

import sys

from portfolio_sim.cli import main

if __name__ == "__main__":  # multiprocessing "spawn" re-imports modules in workers
    sys.exit(main())
