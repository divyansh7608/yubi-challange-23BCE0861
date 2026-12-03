"""Random streams for client generation, independent of the market simulator.

The market simulator seeds itself with ``SeedSequence(seed)``. Clients use
``SeedSequence([seed, CLIENTS_DOMAIN_TAG])``: different entropy, so a statistically independent
stream derived from the *same* user-facing seed. Consequences:

* generating clients never consumes market randomness, and the market never reads client config,
  so changing anything in the ``clients:`` section cannot change a market path;
* the client stream is split again into a *generator* stream (onboarding) and an *events*
  stream, so changing event settings never changes the generated client population.
"""

from __future__ import annotations

import numpy as np

CLIENTS_DOMAIN_TAG = 0x434C4E54
"""ASCII "CLNT": domain-separation constant mixed into the client seed."""


def client_streams(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """``(generator_rng, events_rng)`` for ``seed``. Raises ValueError for a negative seed."""
    if seed < 0:
        raise ValueError("seed must be >= 0")
    gen_ss, events_ss = np.random.SeedSequence([seed, CLIENTS_DOMAIN_TAG]).spawn(2)
    return np.random.default_rng(gen_ss), np.random.default_rng(events_ss)
