# Simulators

| p | simulator | runs | median time per run s | estimator s | sampler s | 1 estimator call s | batch of 100 s | 8,192-shot sampler s | peak memory MB |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Aer | 30 | 52.083 | 51.581 | 0.098 | 0.052 | 2.817 | 0.073 | 208.934 |
| 1 | Reference | 30 | 514.614 | 513.282 | 1.038 | 0.539 | 60.455 | 1.025 | 405.273 |
| 2 | Aer | 30 | 68.032 | 67.635 | 0.127 | 0.120 | 5.053 | 0.121 | 208.934 |
| 2 | Reference | 30 | 979.545 | 977.740 | 1.494 | 0.994 | 144.244 | 1.343 | 405.273 |
