"""
Hand-verified cross-runway test instances.
Small enough to compute optimal by inspection.
"""

from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.policies import get_schedule
from models.milp_solver import verify_schedule


def make_instance_1() -> pd.DataFrame:
    """5 aircraft, mixed ARR/DEP. Optimal is straightforward to verify by hand."""
    return pd.DataFrame([
        {"id": "A1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 10, "latest": 610, "weight": 1.0},
        {"id": "A2", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 50, "target": 80, "latest": 680, "weight": 1.0},
        {"id": "D1", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 0, "target": 20, "latest": 620, "weight": 1.0},
        {"id": "D2", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 60, "target": 90, "latest": 690, "weight": 1.0},
        {"id": "A3", "recat": "E", "operation": "ARR", "runway": "25R",
         "earliest": 130, "target": 160, "latest": 760, "weight": 1.0},
    ])


def make_instance_2() -> pd.DataFrame:
    """6 aircraft with wake vortex diversity: C behind D needs less separation."""
    return pd.DataFrame([
        {"id": "X1", "recat": "C", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 0, "latest": 600, "weight": 1.0},
        {"id": "X2", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 50, "target": 80, "latest": 680, "weight": 1.0},
        {"id": "X3", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 100, "target": 130, "latest": 730, "weight": 1.0},
        {"id": "Y1", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 10, "target": 40, "latest": 640, "weight": 1.0},
        {"id": "Y2", "recat": "E", "operation": "DEP", "runway": "25L",
         "earliest": 70, "target": 100, "latest": 700, "weight": 1.0},
        {"id": "Y3", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 120, "target": 150, "latest": 750, "weight": 1.0},
    ])


def make_instance_3() -> pd.DataFrame:
    """8 aircraft dense scenario — tests cross-runway under congestion."""
    return pd.DataFrame([
        {"id": "F1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 0, "latest": 600, "weight": 1.0},
        {"id": "F2", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 0, "target": 10, "latest": 610, "weight": 1.0},
        {"id": "F3", "recat": "C", "operation": "ARR", "runway": "25R",
         "earliest": 30, "target": 50, "latest": 650, "weight": 1.0},
        {"id": "F4", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 40, "target": 60, "latest": 660, "weight": 1.0},
        {"id": "F5", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 80, "target": 100, "latest": 700, "weight": 1.0},
        {"id": "F6", "recat": "E", "operation": "DEP", "runway": "25L",
         "earliest": 90, "target": 110, "latest": 710, "weight": 1.0},
        {"id": "F7", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 140, "target": 160, "latest": 760, "weight": 1.0},
        {"id": "F8", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 150, "target": 170, "latest": 770, "weight": 1.0},
    ])


def run_tests():
    instances = [
        ("Instance 1 (5ac basic)", make_instance_1),
        ("Instance 2 (6ac wake diversity)", make_instance_2),
        ("Instance 3 (8ac dense congestion)", make_instance_3),
    ]

    all_pass = True
    for name, factory in instances:
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")
        df = factory()

        for policy in ["FCFS", "CPS", "MILP"]:
            result = get_schedule(df, policy)
            if result is None:
                print(f"  {policy}: INFEASIBLE")
                all_pass = False
                continue

            violations = verify_schedule(result, df)
            status = "PASS" if len(violations) == 0 else "FAIL"
            if status == "FAIL":
                all_pass = False

            print(f"  {policy}: delay={result['objective']:>6.1f}s  "
                  f"status={result['status']:<8s}  "
                  f"violations={len(violations)}  [{status}]")

            for v in violations:
                print(f"    !! {v}")

        fcfs = get_schedule(df, "FCFS")
        milp = get_schedule(df, "MILP")
        if fcfs and milp:
            imp = (1 - milp["objective"] / fcfs["objective"]) * 100 if fcfs["objective"] > 0 else 0
            print(f"  MILP vs FCFS: {imp:+.1f}%")

    print(f"\n{'='*60}")
    print(f"  Overall: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    print(f"{'='*60}")
    return all_pass


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
