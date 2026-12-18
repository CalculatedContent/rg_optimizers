# Reports

The complete local outputs are `WeightWatcher-Cutoff-Review.pdf` and `WeightWatcher-KQ-Atlas.pdf`. GitHub stores them in reviewable parts to stay below the API upload ceiling. Splitting changes PDF object layout, so the part hashes differ from the complete-file hashes. The underlying pages are unchanged.

## Synthesis report

The 17 pages are stored individually as [page 1](Review-page-01.pdf), [page 2](Review-page-02.pdf), [page 3](Review-page-03.pdf), [page 4](Review-page-04.pdf), [page 5](Review-page-05.pdf), [page 6](Review-page-06.pdf), [page 7](Review-page-07.pdf), [page 8](Review-page-08.pdf), [page 9](Review-page-09.pdf), [page 10](Review-page-10.pdf), [page 11](Review-page-11.pdf), [page 12](Review-page-12.pdf), [page 13](Review-page-13.pdf), [page 14](Review-page-14.pdf), [page 15](Review-page-15.pdf), [page 16](Review-page-16.pdf) and [page 17](Review-page-17.pdf).

## K/Q atlas

- [Pages 1-44](KQ-Atlas-01.pdf)
- [Pages 45-88](KQ-Atlas-02.pdf)
- [Pages 89-132](KQ-Atlas-03.pdf)
- [Pages 133-176](KQ-Atlas-04.pdf)
- [Pages 177-220](KQ-Atlas-05.pdf)
- [Pages 221-264](KQ-Atlas-06.pdf)
- [Pages 265-308](KQ-Atlas-07.pdf)
- [Pages 309-352](KQ-Atlas-08.pdf)
- [Pages 353-396](KQ-Atlas-09.pdf)
- [Pages 397-440](KQ-Atlas-10.pdf)
- [Pages 441-484](KQ-Atlas-11.pdf)
- [Pages 485-524](KQ-Atlas-12.pdf)

The atlas includes one page for each of the 524 K/Q matrix observations. It overlays the empirical CCDF with native WWFit MLE, native Slope-MP and a resolved WeightWatcher 0.9.3 Silverstein fit. Each page reports fitted alpha, population onset, observed threshold, retained rank, strict exceedance count, rank alpha, conditional KS, log-CCDF RMSE, old and new ERG gaps, curvature peaks, vector entropy, participation, localization, shuffle distance, trap flags and checkpoint perplexity when available.

Run `python dyadic/review/report.py` from `grid/` to rebuild the 17-page synthesis. Run the atlas module through the same report helpers to rebuild the 524-page atlas. [Complete-file hashes](REPORT_SHA256SUMS.txt) and [part hashes](PART_SHA256SUMS.txt) accompany the outputs.
