# Statistics

`bootstrap.py` is the canonical implementation:

- paired window resampling: 10,000 draws, seed 42;
- percentile interval: 2.5% / 97.5%;
- shared-draw ratio intervals;
- trajectory-level cluster bootstrap preserving all windows in a cluster.

`summary.py` contains small schema adapters for the public compressor,
Q-Former and Beacon result JSONL formats.
