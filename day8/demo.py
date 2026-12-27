"""Invented, deterministic records for software tests only; NOT real sleep observations."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .validation import TARGET


def synthetic_data(n=60, seed=17):
    rng=np.random.default_rng(seed)
    rows=[]
    for i in range(n):
        y=i%2
        sleep=round(7.2-0.55*y+rng.normal(0,.45),2)
        stress=int(np.clip(round(4+2*y+rng.normal(0,1.3)),1,10))
        row={"Gender": rng.choice(["Male","Female"]), "Age": 20+2*i,
             "Occupation": ["Engineer","Nurse","Teacher"][i%3],
             "Sleep Duration": sleep, "Physical Activity Level": int(rng.integers(25,90)),
             "Stress Level": stress, "BMI Category": rng.choice(["Normal","Overweight"]),
             "Systolic_BP": int(rng.integers(105,145)), "Diastolic_BP": int(rng.integers(65,90)),
             "Heart Rate": int(rng.integers(60,95)), "Daily Steps": int(rng.integers(3000,10000)),
             TARGET: y}
        rows.append(row)
        if i%3==0:
            rows.append(row.copy())  # exact duplication
        if i%4==0:
            near=row.copy(); near["Sleep Duration"]+=.05; rows.append(near) # linked
    return pd.DataFrame(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="reports/day8_demo_data.csv")
    a=p.parse_args()
    path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True)
    synthetic_data().to_csv(path,index=False)
    print(f"Wrote SYNTHETIC dataset: {path}")
