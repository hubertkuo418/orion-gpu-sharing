| Workload | System | SLO (ms) | service p95 (ms) | % requests over SLO | client p99 (ms) | BE it/s | runs |
|---|---|---|---|---|---|---|---|
| mnet_mnet | static_default | 3.2 | 2.94 | 3.9 ± 0.3 | 5.52 | 11.03 ± 0.01 | 3 |
| mnet_mnet | static_aggressive | 3.2 | 4.07 | 14.6 ± 0.2 | 7.03 | 11.28 ± 0.02 | 3 |
| mnet_mnet | static_conservative | 3.2 | 2.78 | 3.4 ± 0.2 | 5.16 | 10.97 ± 0.00 | 3 |
| mnet_mnet | orion_adapt | 3.2 | 2.90 | 3.8 ± 0.1 | 5.34 | 11.01 ± 0.01 | 3 |
| mnet_mnet | adapt_from_aggressive | 3.2 | 2.93 | 3.9 ± 0.7 | 5.58 | 11.03 ± 0.03 | 3 |
| mnet_rnet | static_default | 4.6 | 4.93 | 7.4 ± 0.4 | 12.43 | 9.92 ± 0.01 | 3 |
| mnet_rnet | static_aggressive | 4.6 | 6.76 | 55.3 ± 1.2 | 20.82 | 10.16 ± 0.01 | 3 |
| mnet_rnet | static_conservative | 4.6 | 4.90 | 7.0 ± 0.7 | 11.95 | 9.82 ± 0.01 | 3 |
| mnet_rnet | orion_adapt | 4.6 | 5.13 | 8.1 ± 0.4 | 12.23 | 9.80 ± 0.01 | 3 |
| mnet_rnet | adapt_from_aggressive | 4.6 | 5.16 | 7.9 ± 0.5 | 12.24 | 9.83 ± 0.00 | 3 |
| rnet_mnet | static_default | 3.2 | 1.87 | 0.1 ± 0.0 | 3.77 | 10.23 ± 0.00 | 3 |
| rnet_mnet | static_aggressive | 3.2 | 4.11 | 22.8 ± 0.4 | 8.46 | 10.49 ± 0.01 | 3 |
| rnet_mnet | static_conservative | 3.2 | 1.87 | 0.1 ± 0.0 | 3.60 | 10.21 ± 0.00 | 3 |
| rnet_mnet | orion_adapt | 3.2 | 2.53 | 0.3 ± 0.0 | 5.35 | 10.40 ± 0.01 | 3 |
| rnet_mnet | adapt_from_aggressive | 3.2 | 2.70 | 0.5 ± 0.0 | 5.55 | 10.43 ± 0.01 | 3 |
| rnet_rnet | static_default | 4.6 | 4.03 | 0.6 ± 0.3 | 10.44 | 9.17 ± 0.03 | 3 |
| rnet_rnet | static_aggressive | 4.6 | 6.43 | 55.3 ± 1.2 | 21.94 | 9.40 ± 0.01 | 3 |
| rnet_rnet | static_conservative | 4.6 | 4.04 | 0.6 ± 0.2 | 10.38 | 9.15 ± 0.01 | 3 |
| rnet_rnet | orion_adapt | 4.6 | 4.16 | 0.7 ± 0.0 | 11.38 | 9.23 ± 0.01 | 3 |
| rnet_rnet | adapt_from_aggressive | 4.6 | 4.20 | 1.6 ± 0.2 | 10.80 | 9.23 ± 0.02 | 3 |
