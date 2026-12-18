# What changed when the overlap study grew from 16 to 64 seeds?

The extra 48 seeds **did not reproduce the initial advantage of the
10/20/30% Joint AD start on square matrices**. The favorable first result
came from 16 independent seed clusters, each shared across four closely
related spectra. Bootstrap intervals within a small set of clusters did
not anticipate the reversal on the next draws.

![Paired differences for the first 16, additional 48, and all 64 seeds](replication.png)

The primary endpoint is a fitted **population onset** within 25% of
the true 1.2, so accepted onsets in [0.9, 1.5] count as hits. A rejected
fit counts as a miss. In the matched local comparison on square matrices,
we found the following.

| Seeds | AD | Four windows | 10/20/30% | 10/20/30% minus AD, percentage points (95% interval) |
|---|---:|---:|---:|---:|
| First 16 | 37/64 | 42/64 | 48/64 | +17.2 (+3.1, +34.4) |
| Next 48 | 133/192 | 139/192 | 115/192 | −9.4 (−20.3, +1.0) |
| All 64 | 170/256 | 181/256 | 163/256 | −2.7 (−12.1, +6.6) |

On the additional square cases, the 10/20/30% center gained 17, lost 35,
and tied 140 against AD. The pooled estimate is 30 gains, 37 losses and
189 ties. Four windows led AD by 4.3 points on all square cases (−3.5 to
+12.9). This supports investigating the start as an option. These results
provide little basis for making it the sole default.

## What the GitHub Actions experiment found

[Run 50219674382](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50219674382),
[job 154883890769](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50219674382/job/154883890769)
completed successfully. It evaluated 12 grid scores per spectrum and
refined five single starts on 768 controls with a population tail and 192
pure MP controls. The [parent design](../README.md) describes the 128 × N
Gaussian draws, fixed count six, onset 1.2 and paired bulk jitter, tail
curvature and combined distortions. The aspect ratios Q = N/128 are
1, 1.25 and 3. Each seed supplies the same Gaussian columns across shapes.
The 64 seeds include the first 16. The next 48 form the independent extension.

| Actions single start | Hits, Q = 1 | Q = 1.25 | Q = 3 | All hits | Three-part hits | Mean onset error | MP valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full AD grid | 171 | 171 | 194 | 536/768 | 162 | 42.0% | 85/192 |
| Slope-MP | 140 | 180 | 202 | 522/768 | 148 | 38.6% | 73/192 |
| Four windows | 180 | 157 | 166 | 503/768 | 158 | 55.9% | 97/192 |
| Six windows | 139 | 130 | 132 | 401/768 | 94 | 89.8% | 93/192 |
