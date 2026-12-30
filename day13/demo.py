"""Build a fresh synthetic chain for local integration testing."""
from pathlib import Path
from day12.demo import create as previous
from day12.analyze import run

def create(root):
    root=Path(root)
    data=previous(root)
    run(data,root,root/"day12",synthetic=True,n_boot=10,plots=False)
    return data

if __name__=="__main__":
    import sys
    create(sys.argv[1])
