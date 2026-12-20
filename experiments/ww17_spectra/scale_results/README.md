# WeightWatcher results

Means use the same eligible matrices for WWFit and Slope MP. SD is the sample standard deviation over these matrices. The last two columns count all finite, converged estimates before screening.

|Model|Role|Paired / total|WWFit α ± SD|Slope MP α ± SD|WWFit OK|Slope MP OK|
|---|---|---:|---:|---:|---:|---:|
|q25-14b|all|206 / 338|5.544 ± 3.340|4.027 ± 1.511|338|222|
|q25-14b|K|42 / 48|5.994 ± 2.638|4.176 ± 1.123|48|42|
|q25-14b|Q|45 / 48|3.683 ± 1.171|2.745 ± 0.587|48|45|
|q25-32b|all|342 / 450|5.518 ± 2.881|4.157 ± 1.456|450|352|
|q25-32b|K|59 / 64|6.848 ± 2.453|3.897 ± 0.919|64|59|
|q25-32b|Q|62 / 64|3.854 ± 1.375|2.629 ± 0.492|64|62|
|q25-72b|all|480 / 562|5.776 ± 3.461|4.219 ± 1.527|562|488|
|q25-72b|K|76 / 80|6.249 ± 3.234|4.029 ± 1.127|80|76|
|q25-72b|Q|78 / 80|3.816 ± 1.118|2.584 ± 0.815|80|78|
|q3-32b|all|345 / 450|4.855 ± 2.165|4.083 ± 1.291|450|360|
|q3-32b|K|63 / 64|4.190 ± 0.806|3.568 ± 0.389|64|63|
|q3-32b|Q|62 / 64|3.418 ± 0.384|2.855 ± 0.401|64|62|
|olmo-32b|all|345 / 450|4.572 ± 2.334|3.751 ± 1.568|450|349|
|olmo-32b|K|63 / 64|3.757 ± 1.173|2.899 ± 0.778|64|63|
|olmo-32b|Q|58 / 64|2.845 ± 0.351|2.193 ± 0.479|64|58|
|moon-instruct|all|3429 / 5209|6.514 ± 3.227|5.141 ± 1.260|5209|4043|
|moon-instruct|KV_A|27 / 27|2.453 ± 0.431|2.126 ± 0.244|27|27|
|moon-instruct|KV_B|26 / 27|6.336 ± 3.246|5.233 ± 0.896|27|27|
|moon-instruct|Q|26 / 27|5.161 ± 3.341|2.925 ± 0.468|27|26|
|vjepag|all|303 / 314|3.813 ± 1.753|2.682 ± 1.030|314|307|
|vjepag|K|52 / 52|3.094 ± 1.269|1.921 ± 0.498|52|52|
|vjepag|Q|52 / 52|2.697 ± 0.886|1.956 ± 0.467|52|52|
|dinog|all|220 / 241|4.540 ± 1.856|3.224 ± 1.198|240|220|
|dinog|K|39 / 40|3.350 ± 0.681|2.362 ± 0.660|40|39|
|dinog|Q|39 / 40|2.905 ± 0.622|2.247 ± 0.576|40|39|

See coverage.csv for missing shards. Matrix roles and shapes vary across models. Use the per-role rows for comparisons. Each NPZ archive is under shards/<group>/spectra.npz and the spectrum column in matrices.csv selects the array.
