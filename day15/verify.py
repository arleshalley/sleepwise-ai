import argparse
from .runtime import DEFAULT
from .checks import verify

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--bundle",default=DEFAULT)
    parser.add_argument("--sha256")
    parser.add_argument("--synthetic",action="store_true")
    args=parser.parse_args()
    verify(args.bundle,args.synthetic,args.sha256)
