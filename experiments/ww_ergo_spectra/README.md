# WeightWatcher fits for every ERGO matrix

The CPU workflow compares WWFit (MLE) with Slope_MP on the same unshuffled spectrum. It uses WeightWatcher 0.9.3 at `8a82ea0e8c9e46c3f347499b74e16080ef19e474` and Amazon-FMR/Ergo-bf16 at `173c7520f36aca27fd694aeb5835c42b1a182827`. The checkpoint contains 32,577 weights across 65 shards. The routed expert count is 63 blocks × 256 experts × two projections, or 32,256 matrices.

The [separate trap run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50723563636) analyzes one random permutation per stored matrix. This experiment never repeats those tests. It compares the two power-law estimates, their cutoffs, fit statistics and tail sizes, and measures spectral entropy, stable rank, participation and ERG gaps. The primary trap comparison uses one row per original weight. The 63 normalization tables and 192 K/Q/V views have separate row types. A further 639 vectors have norm, range, mean, standard deviation and zero counts in their own file.

## Computation and tests

The job reads the exact tensor ranges from each verified shard, promotes BF16 and F32 to float64, and accumulates the smaller unscaled Gram matrix. Both estimators receive all squared singular values in ascending order through WeightWatcher.fit_powerlaw. Each chooses its own tail. Rank diagnostics near zero can differ from direct SVD owing to roundoff in the Gram matrix. The gram_clipped column counts negative eigenvalues removed as roundoff. Substantial negativity or a trace mismatch fails the job. The token embedding and output matrices use row tiles. The fused projection supplies a separate V slice, and the analysis reuses archived K/Q eigenvalues after checking the weight hashes and traces.

The pilot verifies the entire matrix inventory, tests the tiled solver against SVD and reproduces the earlier block 1 K and Q fits. It compares both expert 96 projections with archived native MLE fits and calls WeightWatcher.analyze directly to cross-check the Slope_MP estimates and tail counts. A failed check blocks the full run.

Groups 0–125 each process one expert direction in one block. Groups 126–141 process the other tensors for four consecutive blocks. Groups 142 and 143 cover the vocabulary matrices and the final normalization vector. Each worker saves a binary file of little-endian float64 spectra and a JSONL index. The spectral artifacts are retained for seven days. Read M values from spectrum_file at spectrum_offset bytes and check spectrum_sha256. The tables and figures are saved on a separate results branch.

## Reading the results

Use ERGO_fits.csv for the matrix-level data and by_block.csv or by_role.csv for matched summaries. The two alpha columns are empty for unsuccessful fits, with the reasons in fit_failures.csv. Candidate values and bound flags are diagnostic. New ERG gaps use the fitted Slope_MP onset and retained count. Legacy ERG gaps use Frobenius normalization. Missing crossings remain blank. Missing trap counts remain blank until the independent trap sweep is available.

The report checks every spectrum and matches the trap file by name, role, geometry, byte range and checksum. If the spectral pass finishes first, the report records pending matches. A subsequent report-only workflow can join the same archived results without rereading any model weights. The final joined report requires 32,832 measured rows including the separate scale tables and K/Q/V views.
