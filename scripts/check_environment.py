import sys
import platform

import numpy as np
import pandas as pd
import sklearn
import matplotlib
import seaborn
import streamlit
import shap
import joblib


def main():

    print("=" * 50)
    print("SLEEPWISE AI - ENVIRONMENT CHECK")
    print("=" * 50)

    print(f"Python       : {sys.version.split()[0]}")
    print(f"Platform     : {platform.platform()}")
    print(f"Architecture : {platform.machine()}")

    print("-" * 50)

    print(f"NumPy        : {np.__version__}")
    print(f"Pandas       : {pd.__version__}")
    print(f"Scikit-learn : {sklearn.__version__}")
    print(f"Matplotlib   : {matplotlib.__version__}")
    print(f"Seaborn      : {seaborn.__version__}")
    print(f"Streamlit    : {streamlit.__version__}")
    print(f"SHAP         : {shap.__version__}")
    print(f"Joblib       : {joblib.__version__}")

    print("-" * 50)
    print("Environment verification completed!")
    print("=" * 50)


if __name__ == "__main__":
    main()