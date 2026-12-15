"""Adapter between the GUI and the validated scheduling core.

Every computation goes through the accepted core API:
    chapter3.dataset.load_dataset("vvts")
    chapter3.fcfs.solve_fcfs_ch3()
    chapter3.milp.solve_milp_ch3()
    chapter3.verify.verify_schedule_ch3()
    chapter3.des.run_des_ch3() / make_noise_maps()

The adapter adds only presentation-level work: input validation for
user-chosen CSVs, KPI packaging, paired Monte-Carlo statistics with a
Student-t 95% CI, and result-folder handling that works both from source
and from a frozen (PyInstaller) executable.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chapter3.dataset import load_dataset, VVTS_SOURCE_PATH  # noqa: E402
from chapter3.params import Chapter3Params, rot  # noqa: E402
from chapter3.fcfs import solve_fcfs_ch3  # noqa: E402
from chapter3.milp import solve_milp_ch3, SolveStatus, MIP_GAP_UNAVAILABLE  # noqa: E402
from chapter3.verify import verify_schedule_ch3  # noqa: E402
from chapter3.des import run_des_ch3, make_noise_maps  # noqa: E402
from chapter3.experiments import plan_kpis, des_kpis  # noqa: E402

DATA_PROVENANCE_NOTE = (
    "Dữ liệu chuyến bay được tái dựng từ FR24 (VVTS, 26/06/2026, "
    "17:00–18:30). Phân công ARR→25R và DEP→25L là giả định kịch bản "
    "khai thác phân luồng, không phải đường băng quan sát trực tiếp "
    "từ FR24."
)

REQUIRED_CSV_COLUMNS = ("id", "recat", "operation", "runway",
                        "earliest", "target", "latest")


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def default_results_dir() -> Path:
    """Result folder NEXT TO the exe when frozen (never the PyInstaller
    temp dir); results_app/ in the project when running from source."""
    if is_frozen():
        base = Path(sys.executable).resolve().parent
    else:
        base = Path(__file__).resolve().parent.parent
    out = base / "ket_qua"
    out.mkdir(parents=True, exist_ok=True)
    return out


# ── Data loading ──────────────────────────────────────────────────────────

def validate_user_csv(df: pd.DataFrame) -> list[str]:
    """Structural validation for a user-chosen CSV (flight count is free,
    everything else must match the model contract)."""
    errs: list[str] = []
    missing = [c for c in REQUIRED_CSV_COLUMNS if c not in df.columns]
    if missing:
        return [f"Thiếu cột bắt buộc: {missing}"]
    if len(df) == 0:
        return ["Tệp CSV không có chuyến bay nào"]
    ids = list(df["id"])
    if len(ids) != len(set(ids)):
        errs.append("Trùng mã chuyến (id)")
    bad_op = df[~df["operation"].isin(["ARR", "DEP"])]
    if len(bad_op):
        errs.append(f"operation phải là ARR/DEP (sai: {list(bad_op['id'])})")
    bad_rwy = df[~(((df["operation"] == "ARR") & (df["runway"] == "25R")) |
                   ((df["operation"] == "DEP") & (df["runway"] == "25L")))]
    if len(bad_rwy):
        errs.append(f"Sai phân công đường băng (ARR→25R, DEP→25L): "
                    f"{list(bad_rwy['id'])}")
    for col in ("earliest", "target", "latest"):
        if not pd.api.types.is_numeric_dtype(df[col]):
            errs.append(f"Cột {col} phải là số (giây)")
    if not errs:
        if (df["earliest"] > df["target"]).any() or (df["target"] > df["latest"]).any():
            errs.append("Phải có earliest <= target <= latest cho mọi chuyến")
    return errs


def load_default_data() -> dict:
    """Load the packaged VVTS instance (source folder when present,
    otherwise the cached copy bundled with the app)."""
    df = load_dataset("vvts")
    return _describe(df, source="Bộ dữ liệu VVTS mặc định (FR24)")


def load_csv_data(path: str | Path) -> dict:
    df = pd.read_csv(path, encoding="utf-8-sig")
    errs = validate_user_csv(df)
    if errs:
        raise ValueError("; ".join(errs))
    if "weight" not in df.columns:
        df["weight"] = 1.0
    return _describe(df, source=str(path))


def _describe(df: pd.DataFrame, source: str) -> dict:
    return {
        "df": df,
        "source": source,
        "n": int(len(df)),
        "n_arr": int((df["operation"] == "ARR").sum()),
        "n_dep": int((df["operation"] == "DEP").sum()),
    }


# ── Scheduling ────────────────────────────────────────────────────────────

def make_params() -> Chapter3Params:
    """Base scenario: R1–R5 on, lambda = 1."""
    return Chapter3Params()


def run_fcfs(df: pd.DataFrame, params: Chapter3Params) -> dict:
    res = solve_fcfs_ch3(df, params)
    out = {
        "policy": "FCFS",
        "status": res["status"],
        "objective": res["objective"],
        "solve_time": res["solve_time"],
        "schedule": res["schedule"],
        "infeasible_reason": res.get("infeasible_reason"),
        "solver_summary": None,
    }
    if res["schedule"] is not None:
        out["violations"] = verify_schedule_ch3(res["schedule"], df, params)
        out["kpis"] = plan_kpis(res["schedule"], params)
    else:
        out["violations"] = None
        out["kpis"] = None
    return out


def run_milp(df: pd.DataFrame, params: Chapter3Params) -> dict:
    res = solve_milp_ch3(df, params)
    info = res["solver_info"]
    gap = info["mip_gap"]
    out = {
        "policy": "MILP",
        "status": res["status"],
        "objective": res["objective"],
        "solve_time": res["solve_time"],
        "schedule": res["schedule"],
        "solver_summary": {
            "status": res["status"],
            "termination_reason": res["termination_reason"],
            "cbc_result_line": info["cbc_result_line"],
            "mip_gap": gap,
            "mip_gap_text": (f"{gap:.4f}" if isinstance(gap, (int, float))
                             else "không khả dụng"),
            "n_variables": res["n_variables"],
            "n_constraints": res["n_constraints"],
            "solve_time": res["solve_time"],
            "time_limit": info["time_limit"],
        },
    }
    if res["schedule"] is not None:
        out["violations"] = verify_schedule_ch3(res["schedule"], df, params)
        out["kpis"] = plan_kpis(res["schedule"], params)
    else:
        out["violations"] = None
        out["kpis"] = None
    return out


def comparison_kpis(fcfs: dict, milp: dict) -> dict | None:
    """MILP-vs-FCFS reduction on the plan objective and total delay."""
    if not fcfs.get("kpis") or not milp.get("kpis"):
        return None
    f_tot = fcfs["kpis"]["delay"]["total"]
    m_tot = milp["kpis"]["delay"]["total"]
    out = {
        "fcfs_total_delay": f_tot,
        "milp_total_delay": m_tot,
        "delay_reduction_s": round(f_tot - m_tot, 1),
        "delay_reduction_pct": (round((f_tot - m_tot) / f_tot * 100, 1)
                                if f_tot > 0 else None),
        "fcfs_objective": fcfs["objective"],
        "milp_objective": milp["objective"],
    }
    if fcfs["objective"] and fcfs["objective"] > 0 and milp["objective"] is not None:
        out["objective_reduction_pct"] = round(
            (fcfs["objective"] - milp["objective"]) / fcfs["objective"] * 100, 1)
    return out


# ── DES ───────────────────────────────────────────────────────────────────

def run_des_zero_noise(df: pd.DataFrame, schedules: dict[str, pd.DataFrame],
                       params: Chapter3Params) -> dict:
    """Deterministic DES check: a feasible plan must replay exactly with
    0 overlaps on 25L and 0 separation waits."""
    out = {}
    for name, sched in schedules.items():
        res = run_des_ch3(sched, params)
        frame = res.to_frame()
        merged = frame.merge(
            sched[["id", "scheduled_time"]].rename(columns={"id": "flight_id"}),
            on="flight_id", how="left")
        max_dev = float((merged["actual_start"]
                         - merged["scheduled_time"]).abs().max())
        out[name] = {
            "kpis": des_kpis(res, params),
            "overlaps": res.overlap_violations_25L(),
            "max_start_deviation_s": round(max_dev, 2),
            "reproduces_plan": max_dev < 1.0,
            "events": frame,
        }
    return out


# ── Monte Carlo (paired, Student-t CI) ────────────────────────────────────

# Two-sided 95% Student-t critical values, interpolated linearly in 1/df.
_T95 = [(1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (5, 2.571),
        (6, 2.447), (7, 2.365), (8, 2.306), (9, 2.262), (10, 2.228),
        (12, 2.179), (15, 2.131), (20, 2.086), (25, 2.060), (30, 2.042),
        (40, 2.021), (60, 2.000), (80, 1.990), (100, 1.984), (120, 1.980)]


def t_crit_95(dof: int) -> float:
    """Two-sided 95% Student-t critical value (table + 1/df interpolation;
    1.960 beyond df=120)."""
    if dof <= 0:
        return float("nan")
    for df_i, t_i in _T95:
        if dof == df_i:
            return t_i
    if dof > 120:
        return 1.960
    lo = max((p for p in _T95 if p[0] < dof), key=lambda p: p[0])
    hi = min((p for p in _T95 if p[0] > dof), key=lambda p: p[0])
    x = (1 / dof - 1 / lo[0]) / (1 / hi[0] - 1 / lo[0])
    return lo[1] + x * (hi[1] - lo[1])


def run_monte_carlo_paired(df: pd.DataFrame,
                           schedules: dict[str, pd.DataFrame],
                           params: Chapter3Params,
                           n_reps: int, eta_sigma: float, base_seed: int,
                           progress_cb=None) -> dict:
    """Paired Monte Carlo: rep k uses seed base_seed+k and the SAME noise
    maps for every policy. Returns per-rep rows + Student-t 95% CIs."""
    rows = []
    for rep in range(n_reps):
        seed = base_seed + rep
        eta, rd = make_noise_maps(df, seed, eta_sigma=eta_sigma)
        row = {"rep": rep, "seed": seed}
        for name, sched in schedules.items():
            res = run_des_ch3(sched, params, eta_noise=eta, rot_delta=rd)
            k = des_kpis(res, params)
            row[f"{name}_total_delay"] = k["delay"]["total"]
            row[f"{name}_mean_delay"] = k["delay"]["mean"]
            row[f"{name}_max_delay"] = k["delay"]["max"]
            row[f"{name}_p95_delay"] = k["delay"]["p95"]
            row[f"{name}_cross_wait_mean"] = k.get("crossing_wait", {}).get("mean", 0.0)
            row[f"{name}_cross_wait_max"] = k.get("crossing_wait", {}).get("max", 0.0)
            row[f"{name}_n_exceed_w_cross"] = k.get("n_exceed_w_cross", 0)
            row[f"{name}_n_25L_overlaps"] = k["n_25L_overlaps"]
        rows.append(row)
        if progress_cb:
            progress_cb(rep + 1, n_reps)

    per_rep = pd.DataFrame(rows)
    # t_crit_95 uses an exact/interpolated Student-t table up to df=120;
    # beyond that it returns 1.960, i.e. the normal approximation — the
    # reported method label must say so honestly.
    if n_reps - 1 <= 120:
        ci_method = "Student-t (bảng tra, nội suy theo 1/df)"
    else:
        ci_method = ("xấp xỉ chuẩn (z ≈ 1.960) — số lần lặp > 121 vượt "
                     "bảng tra Student-t")
    out = {"n_reps": n_reps, "eta_sigma": eta_sigma, "base_seed": base_seed,
           "ci_method": ci_method,
           "per_rep": per_rep}

    if "fcfs" in schedules and "milp" in schedules:
        diff = (per_rep["fcfs_total_delay"]
                - per_rep["milp_total_delay"]).to_numpy(dtype=float)
        n = len(diff)
        t_c = t_crit_95(n - 1) if n > 1 else float("nan")
        half = (t_c * diff.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        f_mean = float(per_rep["fcfs_total_delay"].mean())
        out["paired"] = {
            "fcfs_total_mean": round(f_mean, 1),
            "milp_total_mean": round(float(per_rep["milp_total_delay"].mean()), 1),
            "diff_mean": round(float(diff.mean()), 1),
            "diff_ci95_half": round(float(half), 1),
            "t_critical": round(float(t_c), 3),
            "reduction_pct": (round(float(diff.mean()) / f_mean * 100, 1)
                              if f_mean > 0 else None),
            "milp_better_in_reps": int((diff > 0).sum()),
            "fcfs_better_in_reps": int((diff < 0).sum()),
            "ties_in_reps": int((diff == 0).sum()),
            "overlaps_total": int(per_rep["fcfs_n_25L_overlaps"].sum()
                                  + per_rep["milp_n_25L_overlaps"].sum()),
            "exceed_w_cross_total": int(per_rep["fcfs_n_exceed_w_cross"].sum()
                                        + per_rep["milp_n_exceed_w_cross"].sum()),
        }
    return out


def run_des_single_rep(df: pd.DataFrame,
                       schedules: dict[str, pd.DataFrame],
                       params: Chapter3Params,
                       seed: int, eta_sigma: float) -> dict:
    """One specific noisy DES replication for the 'view one run' panel.

    Presentation-only wrapper: reuses make_noise_maps + run_des_ch3 with
    the exact same conventions as run_monte_carlo_paired (rep k of a
    Monte-Carlo run corresponds to seed = base_seed + k). Returns the
    per-flight event frames actually produced by the DES core.
    """
    eta, rd = make_noise_maps(df, seed, eta_sigma=eta_sigma)
    out = {"seed": seed, "eta_sigma": eta_sigma, "policies": {}}
    for name, sched in schedules.items():
        res = run_des_ch3(sched, params, eta_noise=eta, rot_delta=rd)
        frame = res.to_frame().merge(
            sched[["id", "scheduled_time"]].rename(columns={"id": "flight_id"}),
            on="flight_id", how="left")
        frame["deviation"] = frame["actual_start"] - frame["scheduled_time"]
        out["policies"][name] = {
            "events": frame,
            "kpis": des_kpis(res, params),
            "overlaps": res.overlap_violations_25L(),
        }
    return out


# ── Exports ───────────────────────────────────────────────────────────────

def export_schedule_csv(schedule: pd.DataFrame, path: Path) -> None:
    schedule.to_csv(path, index=False, encoding="utf-8-sig")


def export_kpis(fcfs: dict | None, milp: dict | None, comparison: dict | None,
                des: dict | None, path_json: Path, path_csv: Path) -> None:
    blob = {
        "fcfs": _kpi_blob(fcfs),
        "milp": _kpi_blob(milp),
        "comparison": comparison,
        "des_zero_noise": ({k: {kk: vv for kk, vv in v.items() if kk != "events"}
                            for k, v in des.items()} if des else None),
    }
    path_json.write_text(json.dumps(blob, indent=2, ensure_ascii=False,
                                    default=str), encoding="utf-8")
    rows = []
    for name, res in (("FCFS", fcfs), ("MILP", milp)):
        if not res or not res.get("kpis"):
            continue
        k = res["kpis"]
        row = {"phuong_an": name,
               "trang_thai": res["status"],
               "objective": res["objective"],
               "tong_tre_s": k["delay"]["total"],
               "tre_tb_s": k["delay"]["mean"],
               "tre_max_s": k["delay"]["max"],
               "tre_p95_s": k["delay"]["p95"],
               "tong_cho_cat_s": k.get("crossing_wait", {}).get("total"),
               "cho_cat_max_s": k.get("crossing_wait", {}).get("max"),
               "so_vuot_w_cross": k.get("n_exceed_w_cross"),
               "so_vi_pham_verify": len(res["violations"] or []),
               "thoi_gian_giai_s": res["solve_time"]}
        if res.get("solver_summary"):
            s = res["solver_summary"]
            row.update({"mip_gap": s["mip_gap_text"],
                        "so_bien": s["n_variables"],
                        "so_rang_buoc": s["n_constraints"]})
        rows.append(row)
    pd.DataFrame(rows).to_csv(path_csv, index=False, encoding="utf-8-sig")


def _kpi_blob(res: dict | None) -> dict | None:
    if not res:
        return None
    return {k: v for k, v in res.items() if k not in ("schedule",)}
