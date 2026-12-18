# Reports

The complete local outputs are `WeightWatcher-Cutoff-Review.pdf` and `WeightWatcher-KQ-Atlas.pdf`. GitHub stores them in reviewable parts to stay below the API upload ceiling. Splitting changes PDF object layout, so the part hashes differ from the complete-file hashes. The underlying pages are unchanged.

## Synthesis report

- [Pages 1-9](WeightWatcher-Cutoff-Review-part-01.pdf)
- [Pages 10-17](WeightWatcher-Cutoff-Review-part-02.pdf)

## K/Q atlas

- [Pages 1-66](WeightWatcher-KQ-Atlas-part-01.pdf)
- [Pages 67-132](WeightWatcher-KQ-Atlas-part-02.pdf)
- [Pages 133-198](WeightWatcher-KQ-Atlas-part-03.pdf)
- [Pages 199-264](WeightWatcher-KQ-Atlas-part-04.pdf)
- [Pages 265-330](WeightWatcher-KQ-Atlas-part-05.pdf)
- [Pages 331-396](WeightWatcher-KQ-Atlas-part-06.pdf)
- [Pages 397-462](WeightWatcher-KQ-Atlas-part-07.pdf)
- [Pages 463-524](WeightWatcher-KQ-Atlas-part-08.pdf)

The atlas includes one page for each of the 524 K/Q matrix observations. It overlays the empirical CCDF with native WWFit MLE, native Slope-MP and a resolved WeightWatcher 0.9.3 Silverstein fit. Each page reports fitted alpha, population onset, observed threshold, retained rank, strict exceedance count, rank alpha, conditional KS, log-CCDF RMSE, old and new ERG gaps, curvature peaks, vector entropy, participation, localization, shuffle distance, trap flags and checkpoint perplexity when available.

Run `python dyadic/review/report.py` from `grid/` to rebuild the 17-page synthesis. Run the atlas module through the same report helpers to rebuild the 524-page atlas. [Complete-file hashes](REPORT_SHA256SUMS.txt) and [part hashes](PART_SHA256SUMS.txt) accompany the outputs.
