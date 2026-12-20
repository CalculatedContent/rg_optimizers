# WeightWatcher results

Means use the same eligible matrices for WWFit and Slope MP. SD is the sample standard deviation over these matrices. The last two columns count all finite, converged estimates before screening.

|Model|Role|Paired / total|WWFit α ± SD|Slope MP α ± SD|WWFit OK|Slope MP OK|
|---|---|---:|---:|---:|---:|---:|
|q3-8b|all|162 / 254|4.801 ± 2.345|3.957 ± 1.355|254|172|
|q3-8b|K|35 / 36|4.307 ± 0.856|3.622 ± 0.347|36|35|
|q3-8b|Q|36 / 36|3.293 ± 0.378|2.594 ± 0.361|36|36|
|q35-9b|all|347 / 479|4.131 ± 1.829|3.369 ± 1.061|479|368|
|q35-9b|K|26 / 32|3.324 ± 0.794|3.165 ± 0.456|32|26|
|q35-9b|Q|26 / 32|3.325 ± 0.571|2.917 ± 0.701|32|26|
|q35-27b|all|652 / 783|4.258 ± 2.203|3.593 ± 1.210|783|656|
|q35-27b|K|57 / 64|3.696 ± 0.921|3.477 ± 0.540|64|57|
|q35-27b|Q|54 / 64|3.403 ± 0.550|3.113 ± 0.459|64|54|
|q4-35b|all|23997 / 32517|5.557 ± 2.048|4.897 ± 1.226|32394|30623|
|q4-35b|K|38 / 40|3.490 ± 1.830|2.764 ± 0.695|40|39|
|q4-35b|Q|36 / 40|3.428 ± 0.766|2.663 ± 0.392|40|36|
|kimi-48b|all|14401 / 20285|6.506 ± 3.111|5.251 ± 1.166|20285|17447|
|kimi-48b|K|19 / 20|3.149 ± 0.900|3.010 ± 0.732|20|19|
|kimi-48b|KV_A|6 / 7|3.509 ± 1.658|3.518 ± 1.476|7|7|
|kimi-48b|KV_B|3 / 7|6.108 ± 1.082|5.987 ± 0.889|7|7|
|kimi-48b|Q|26 / 27|3.597 ± 2.213|2.809 ± 0.571|27|26|

See coverage.csv for missing shards. Matrix roles and shapes vary across models. Use the per-role rows for comparisons. Each NPZ archive is under shards/<group>/spectra.npz and the spectrum column in matrices.csv selects the array.
