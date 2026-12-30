"""Build a private synthetic chain for integration tests only."""
from pathlib import Path
from unittest.mock import patch
from day9.demo import generate
from day9.search import candidates
from day9.nested import run as run9
from day10.nested import run as run10
from day11.analyze import run as run11

def create(root):
    d=Path(root)
    raw,m,meta=generate(d/'day8')
    grid=[c for c in candidates() if c.baseline or c.candidate_id in ('lr_04','gb_09')]
    with patch('day9.nested.candidates',return_value=grid):
        run9(raw,m,meta,d/'day9',synthetic=True,n_boot=10)
    with patch('day10.nested.candidates',return_value=grid):
        run10(raw,m,meta,d/'day9',d/'day10',synthetic=True,n_boot=10)
    run11(raw,m,meta,d/'day9',d/'day10',d/'day11',synthetic=True,n_boot=10,
          permutation_repeats=2,background_groups=3)
    return d/'day8/synthetic_data.csv'

if __name__=='__main__':
    import sys
    create(sys.argv[1])
