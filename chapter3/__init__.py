"""Chapter 3 v3 implementation package.

Static one-shot scheduling of 50 flights (24 ARR on 25R, 26 DEP on 25L)
with the runway-crossing extension (R5). Compares FCFS vs MILP only.
No rolling horizon, no CPS, no boundary state, no fixed_schedule.

Legacy modules under models/ are kept for reference but are NOT imported
by this package's experiment flow.
"""
