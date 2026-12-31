"""Generate synthetic dependencies in a fresh directory."""
from pathlib import Path
from day13.demo import create as prior
from day13.analyze import run


def create(root):
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Use a fresh synthetic directory")
    data = prior(root)
    run(data, root, root/"day13", synthetic=True, B=4, plots=False)
    return data


if __name__ == "__main__":
    import sys
    create(sys.argv[1])
