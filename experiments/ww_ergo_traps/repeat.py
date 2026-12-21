"""Additional seeded runs, each through WeightWatcher's public analyze method."""
from functools import lru_cache
import sys,scan

if __name__=='__main__':
    block=int(sys.argv[1])
    role=sys.argv[2]
    assert role in ('Q','K')
    # The immutable HTTP byte ranges are identical across shuffles in one process.
    scan.read=lru_cache(maxsize=6)(scan.read)
    for seed_index in range(1,5 if role=='K' else 2):
        scan.block(block,role,seed_index)
