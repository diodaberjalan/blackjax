# ParisMC example targets and data

`docs/examples/parismc.md` uses:

- `targets.py` for analytic target definitions;
- `examples/data/original_evalmatched_trd_summary.csv` contains the compact
  recorded original, evaluation-matched, and TRD results.

Construct ParisMC and TRD through the public API:

```python
raw_config = blackjax.parismc.original_recommended_config(ndim)
raw = blackjax.parismc(logdensity_fn, **raw_config)

trd_config = blackjax.parismc.trd_config(ndim)
trd = blackjax.parismc.trd(logdensity_fn, ndim=ndim, config=trd_config)
```

See `docs/parismc.md` and `docs/parismc_modes.md` for the algorithm and workflow
documentation.
