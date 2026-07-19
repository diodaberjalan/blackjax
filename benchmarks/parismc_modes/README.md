# ParisMC tutorial materials

This directory contains the public data and targets supporting
`docs/examples/parismc.md`:

- `targets.py` defines the analytic targets used for validation;
- `examples/data/original_evalmatched_trd_summary.csv` contains the compact
  recorded comparison displayed by the tutorial; and
- the MyST tutorial demonstrates original ParisMC, evaluation matching, and
  the TRD API.

Large development runs, generated figures, and research benchmark runners are
not versioned. Application code should construct the algorithms through the
public API:

```python
raw_config = blackjax.parismc.original_recommended_config(ndim)
raw = blackjax.parismc(logdensity_fn, **raw_config)

trd_config = blackjax.parismc.trd_config(ndim)
trd = blackjax.parismc.trd(logdensity_fn, ndim=ndim, config=trd_config)
```

See `docs/parismc.md` and `docs/parismc_modes.md` for the algorithm and workflow
documentation.
