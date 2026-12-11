"""dptrain: a small, auditable differentially-private training engine.

The engine keeps the complete DP-SGD chain explicit:

    sampling plan -> per-sample gradients -> cross-parameter norms
    -> clipped contribution -> cross-process merge -> noisy optimizer commit
    -> privacy ledger

All numerics are float64 and every stage has a public, independent entry point so
the chain can be compared with a dense reference implementation.
"""

__version__ = "0.1.0"
