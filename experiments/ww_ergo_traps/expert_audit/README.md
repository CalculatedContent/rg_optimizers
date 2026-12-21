# Amazon Ergo correlation traps outside the K/Q scan

We tested the down projection of **block 1, expert 96**, the two adjacent down projections, and the up projection of expert 96 in shard 3. WeightWatcher detected at least one trap for the target down projection in all five shuffles. The median count was 35, with a range of 26–40. The counts vary with the permutation of a fixed matrix.

[Verification table](recheck.csv) · [Expert workflow](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50718064225) · [Value and router workflow](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50717753318) · [K/Q study](../README.md)

| Projection | Expert | Seed | Traps | WWFit α | Random distance | Shuffled maximum / threshold |
|---|---:|---:|---:|---:|---:|---:|
| down | 96 | 20261317 | 31 | 3.12926 | 0.68119 | 1.109 |
| down | 96 | 20271317 | 40 | 3.12926 | 0.68107 | 1.352 |
| down | 96 | 20281317 | 36 | 3.12926 | 0.68168 | 1.144 |
| down | 96 | 20291317 | 26 | 3.12926 | 0.68185 | 1.098 |
| down | 96 | 20301317 | 35 | 3.12926 | 0.68094 | 1.157 |
| down | 95 | 20261316 | 0 | 3.17607 | 0.45600 | 0.966 |
| down | 97 | 20261318 | 0 | 3.31835 | 0.46602 | 0.968 |
| up | 96 | 20262317 | 0 | 3.27355 | 0.68111 | 0.968 |

## Distinct questions

The original public-API scan selected K and Q from the fused attention tensors. Among its 64 queries, 17 had Slope MP α below 2, with zero traps in 18 permutations in total. Block 1's query had Slope MP α = 1.5412 and zero traps on its one shuffle. The expert in the same block is a different matrix. An expert's traps should never be assigned to the query.

One shuffle per projection on all 64 split values and all 63 router kernels returned zero traps. These scopes do not exhaust ERGO. We checked the headers of all 65 shards. Blocks 1 through 63 each contain 256 routed experts, each with one up and one down matrix. This follow-up measured four of those 32,256 routed matrices. It targets a reported anomaly and cannot estimate its frequency.

## What was run

The [checkpoint](https://huggingface.co/Amazon-FMR/Ergo-bf16/tree/173c7520f36aca27fd694aeb5835c42b1a182827) and [WeightWatcher 0.9.3](https://github.com/CalculatedContent/WeightWatcher/tree/8a82ea0e8c9e46c3f347499b74e16080ef19e474) match the earlier K/Q work. For each expert, [expert.py](../expert.py) reads the full matrix directly from the packed BF16 tensor, checks an overlapping subrange, and verifies the byte hash after loading it into a temporary single-expert safetensors file. An initial attempt to map the 35 GB shard exceeded runner memory and produced no results. The single-expert files keep the original matrix shape and type. Their temporary WeightWatcher index is always 0. The original name is in `projection`, with exact source offsets and SHA-256 in each row. For the down projection of expert 96 the byte interval is [6745523208, 6812632072) and the SHA-256 is `db2bc348c8bfe0ebe737f1dea3dd888ee9ea805e01e8c4455ce2441d52a45eac`.

The experiment obtains the temporary layer ID from `describe(include_moe_experts=True)` and passes it to the public API.

```python
watcher.analyze(layers=[idx], randomize=True, ERG=True, svd_method="fast",
                include_moe_experts=True, plot=False)
```

WeightWatcher sets its randomization flag with [randomize or traps](https://github.com/CalculatedContent/WeightWatcher/blob/8a82ea0e8c9e46c3f347499b74e16080ef19e474/weightwatcher/weightwatcher.py#L3717). The reported count is the native `num_traps` field. The verification checks it against `rand_num_spikes` and whether the randomized maximum exceeds the finite-size threshold. The additional analyses use the default WWFit exponent. The K/Q report explicitly uses Slope MP for α.

The [native output archive](expert_audit.zip) contains the inventory, WeightWatcher output, source hashes, versions and seeds, with no weights. Running `python check_records.py` here reconstructs [recheck.csv](recheck.csv) from this archive.
