<!-- Early ramp detection: seconds after a site ramp starts, forecast the rest of the minute. E1/F1 skill with day-block bootstrap q05; E2 = AUC of 'ramp continues'; F2 = AUC gain over the jump size alone. The MIT test month was opened once (nb 44). -->
| Setting | E1 skill | E1 q05 | E1 | F1 skill vs best baseline | F1 q05 | F1 | E2 AUC | E2 | F2 AUC gain | F2 |
|---|---|---|---|---|---|---|---|---|---|---|
| MIT, 1 s, validation | 0.470 | 0.336 | pass | 0.270 | 0.195 | pass | 0.794 | pass | 0.255 | pass |
| MIT, 1 s, test month | 0.544 | 0.365 | pass | 0.363 | 0.228 | pass | 0.815 | pass | 0.287 | pass |
| MIT, 10 s, validation | 0.343 | 0.137 | pass | 0.334 | 0.168 | pass | 0.842 | pass | 0.284 | pass |
| Summit, 10 s, validation | 0.008 | -0.074 | fail | 0.069 | 0.004 | fail | 0.627 | fail | 0.135 | pass |
