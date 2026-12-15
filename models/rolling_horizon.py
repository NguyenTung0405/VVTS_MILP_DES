"""
Phase 2B rolling-horizon orchestrator (repair pass).

Post-freeze EpochState, temporal termination, exception diagnostics,
initial boundary sync, fail-closed verification, numpy normalization.
"""

from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg
from models.policies import get_schedule
from models.milp_solver import verify_rolling_schedule
from models.state_models import (
    FlightStatus, RunwayBoundary, BoundaryState, EpochState,
    classify_to_boundary, validate_epoch_state,
    validate_epoch_progression, validate_state_transition, _freeze_records,
)


def _np(v):
    if isinstance(v, np.str_): return str(v)
    if isinstance(v, np.integer): return int(v)
    if isinstance(v, np.floating): return float(v)
    if isinstance(v, np.bool_): return bool(v)
    return v


def _norm_rec(rec):
    return {k: _np(v) for k, v in rec.items()}


def _rb_map(ib):
    if ib is None: return {}
    m = {}
    for k, rb in ib.runway_boundaries.items():
        m[k] = rb if isinstance(rb, RunwayBoundary) else RunwayBoundary(**dict(rb))
    return m


def _to_df(records):
    if not records: return None
    return pd.DataFrame(list(records.values()))


def _validate_init(df, ib, isched, iexec):
    errs = []
    iids = set(df["id"])
    bexec = set(ib.executed_flight_ids) if ib else set()
    bcomm = set(ib.committed_flight_ids) if ib else set()
    if iexec is not None and ib is not None:
        if set(iexec) != bexec:
            errs.append(f"initial_executed {sorted(iexec)} != boundary.executed {sorted(bexec)}")
    if isched is not None and len(isched) > 0:
        sids = set(isched["id"])
        unk = sids - iids
        if unk: errs.append(f"initial_schedule unknown id(s): {sorted(unk)}")
        dup = isched["id"].duplicated()
        if dup.any(): errs.append(f"initial_schedule duplicate id(s): {sorted(set(isched.loc[dup, 'id']))}")
    if ib is not None and bcomm:
        if isched is not None and len(isched) > 0:
            miss = bcomm - set(isched["id"])
            if miss: errs.append(f"Boundary committed missing from initial_schedule: {sorted(miss)}")
        else:
            errs.append(f"Boundary has committed but no initial_schedule: {sorted(bcomm)}")
    if ib is not None and bexec:
        if isched is not None and len(isched) > 0:
            miss = bexec - set(isched["id"])
            if miss: errs.append(f"Boundary executed missing from initial_schedule: {sorted(miss)}")
    return errs


def _log(ei, ct, le, fe, part, nf, nfx, st, obj, stime, fb, ve):
    return {"epoch": ei, "epoch_start": float(ct), "epoch_end": float(le),
            "freeze_end": float(fe),
            "n_executed": len(part[FlightStatus.EXECUTED]),
            "n_committed": len(part[FlightStatus.COMMITTED]),
            "n_planned": len(part[FlightStatus.PLANNED]),
            "n_future": len(part[FlightStatus.FUTURE]),
            "n_unscheduled": len(part[FlightStatus.UNSCHEDULED]),
            "n_flexible": nf, "n_fixed": nfx, "solver_status": st,
            "objective": obj, "solve_time": stime, "fallback": fb,
            "validation_errors": ve}


def _fail(df, policy, epochs, elog, error, cs, es):
    ar = {}; ar.update(es); ar.update(cs)
    p = pd.DataFrame(list(ar.values())).sort_values("scheduled_time").reset_index(drop=True) if ar else pd.DataFrame()
    return {"schedule": p, "objective": round(float(p["delay"].sum()), 1) if len(p) > 0 else 0.0,
            "status": f"FAILED ({policy}): {error}", "epochs": tuple(epochs),
            "epoch_log": pd.DataFrame(elog) if elog else pd.DataFrame(),
            "n_epochs": len(epochs), "violations": [error], "error": error}


def _validate_input_df(df):
    errs = []
    if df is None or len(df) == 0:
        errs.append("input df is empty/None"); return errs
    required = ("id", "recat", "operation", "runway", "earliest", "target", "latest")
    missing = [c for c in required if c not in df.columns]
    if missing:
        errs.append(f"input df missing required columns: {missing}"); return errs
    if df["id"].isna().any():
        errs.append("input df has null id(s)")
    ids = list(df["id"])
    if len(ids) != len(set(ids)):
        dup = {x for x in ids if ids.count(x) > 1}
        errs.append(f"input df has duplicate id(s): {sorted(dup)}")
    for col in ("earliest", "target", "latest"):
        coerced = pd.to_numeric(df[col], errors="coerce")
        bad = coerced.isna() | coerced.isin([float("inf"), float("-inf")])
        if bad.any():
            errs.append(f"input df has NaN/inf/non-numeric {col} for id(s): {list(df.loc[bad, 'id'])}")
    if not errs:
        bad_et = df["earliest"] > df["target"]
        if bad_et.any():
            errs.append(f"input df earliest > target for id(s): {list(df.loc[bad_et, 'id'])}")
        bad_tl = df["target"] > df["latest"]
        if bad_tl.any():
            errs.append(f"input df target > latest for id(s): {list(df.loc[bad_tl, 'id'])}")
    valid_ops = {"ARR", "DEP"}
    bad_op = ~df["operation"].isin(valid_ops)
    if bad_op.any():
        errs.append(f"input df invalid operation for id(s): {list(df.loc[bad_op, 'id'])}")
    valid_rwy = {"25R", "25L"}
    bad_rwy = ~df["runway"].isin(valid_rwy)
    if bad_rwy.any():
        errs.append(f"input df invalid runway for id(s): {list(df.loc[bad_rwy, 'id'])}")
    return errs


def run_rolling_horizon(
    df, policy="MILP", epoch_start=None,
    freeze_horizon=cfg.HORIZON_SLIDE, lookahead_horizon=cfg.HORIZON_WINDOW,
    rolling_step=cfg.HORIZON_SLIDE,
    initial_boundary=None, initial_schedule=None, initial_executed=None,
    fallback_policy=None, time_limit=cfg.CBC_TIME_LIMIT, **pkw,
):
    """Run true open-loop rolling-horizon scheduling."""
    dferr = _validate_input_df(df)
    if dferr: raise ValueError("Input validation failed: " + "; ".join(dferr))

    if freeze_horizon <= 0: raise ValueError("freeze_horizon must be > 0")
    if lookahead_horizon < freeze_horizon: raise ValueError("lookahead >= freeze")
    if rolling_step < freeze_horizon: raise ValueError(f"rolling_step ({rolling_step}) >= freeze ({freeze_horizon})")

    ie = _validate_init(df, initial_boundary, initial_schedule, initial_executed)
    if ie: raise ValueError("Initial state validation failed: " + "; ".join(ie))

    iids = set(df["id"])
    tmap = dict(zip(df["id"], df["target"]))
    auth_recat = dict(zip(df["id"], df["recat"]))
    auth_op = dict(zip(df["id"], df["operation"]))
    auth_rwy = dict(zip(df["id"], df["runway"]))
    auth_target = dict(zip(df["id"], df["target"]))
    if epoch_start is None: epoch_start = float(df["target"].min())

    abm = _rb_map(initial_boundary)
    if initial_boundary is not None:
        eids = set(initial_boundary.executed_flight_ids)
        bcids = set(initial_boundary.committed_flight_ids)
    else:
        eids = set(initial_executed or [])
        bcids = set()

    cs = {}; es = {}; fe0 = epoch_start + freeze_horizon
    if initial_schedule is not None and len(initial_schedule) > 0:
        _meta_errs = []
        for _, row in initial_schedule.iterrows():
            fid = _np(row["id"])
            if fid not in iids:
                continue
            for mcol, amap in [("recat", auth_recat), ("operation", auth_op),
                               ("runway", auth_rwy), ("target", auth_target)]:
                if mcol in initial_schedule.columns:
                    sv = _np(row[mcol])
                    av = _np(amap[fid])
                    if mcol == "target":
                        if float(sv) != float(av):
                            _meta_errs.append(f"initial_schedule {mcol} mismatch for {fid!r}: sched={sv} vs input={av}")
                    elif sv != av:
                        _meta_errs.append(f"initial_schedule {mcol} mismatch for {fid!r}: sched={sv} vs input={av}")
        if _meta_errs:
            raise ValueError("Initial schedule metadata mismatch: " + "; ".join(_meta_errs))
        for _, row in initial_schedule.iterrows():
            fid = _np(row["id"])
            if fid not in iids:
                continue
            rec = {
                "id": fid,
                "scheduled_time": float(row["scheduled_time"]),
                "delay": round(max(0, float(row["scheduled_time"]) - float(auth_target[fid])), 1),
                "recat": _np(auth_recat[fid]),
                "operation": _np(auth_op[fid]),
                "runway": _np(auth_rwy[fid]),
                "target": float(auth_target[fid]),
            }
            if fid in eids: es[fid] = rec
            elif fid in bcids: cs[fid] = rec
            elif float(rec["scheduled_time"]) < fe0: cs[fid] = rec

    epochs = []; elog = []; prev_part = None
    ct = float(epoch_start); ei = 0
    max_budget = float(df["latest"].max()) + rolling_step * 2
    any_fallback = False; effective_fallback_policy = None

    while len(cs) + len(es) < len(df) and ct <= max_budget:
        fe = ct + freeze_horizon; le = ct + lookahead_horizon
        ssdf = _to_df(cs)

        try:
            ib, ipart = classify_to_boundary(df, ssdf, ct, freeze_horizon,
                lookahead_horizon, executed_flight_ids=eids,
                runway_boundaries=abm, epoch_index=ei, seed=pkw.get("seed"))
        except ValueError as ex:
            return _fail(df, policy, epochs, elog, f"Classification failed at epoch {ei}: {ex}", cs, es)

        flex = [fid for fid in df["id"] if fid not in cs and fid not in eids and tmap[fid] < le]

        if not flex:
            uns = [tmap[fid] for fid in df["id"] if fid not in cs and fid not in eids]
            if not uns: break
            ct = max(ct + rolling_step, float(min(uns)) - freeze_horizon * 0.5)
            ei += 1; continue

        # Include all committed flights in the solver input, UNLESS the time
        # span is very large (sparse traffic), in which case filter to avoid
        # CBC numerical issues. Always include the last committed per runway.
        all_committed_times = [float(rec["scheduled_time"]) for rec in cs.values()]
        if all_committed_times:
            time_span = max(all_committed_times) - min(all_committed_times)
        else:
            time_span = 0
        flex_earliest = min(float(df.loc[df["id"].isin(flex), "earliest"].min()) if flex else 0, ct)
        SPARSE_THRESHOLD = 10000
        if time_span <= SPARSE_THRESHOLD and (not all_committed_times or
                min(all_committed_times) >= flex_earliest - 200):
            # Normal case: include all committed flights.
            relevant_committed = dict(cs)
        else:
            # Sparse case: filter to avoid CBC numerical issues.
            relevant_committed = {
                fid: rec for fid, rec in cs.items()
                if float(rec["scheduled_time"]) >= flex_earliest - 200
            }
        # Always include the last committed flight on each runway.
        for rwy_key in ("25R", "25L"):
            last_on_rwy = None
            last_t = -1e18
            for fid, rec in cs.items():
                if rec.get("runway") == rwy_key and float(rec["scheduled_time"]) > last_t:
                    last_t = float(rec["scheduled_time"])
                    last_on_rwy = fid
            if last_on_rwy and last_on_rwy not in relevant_committed:
                relevant_committed[last_on_rwy] = cs[last_on_rwy]
        relevant_ids = set(flex) | set(relevant_committed.keys())
        wdf = df[df["id"].isin(relevant_ids)].copy()
        fsched = _to_df(relevant_committed)

        # Build a solver-specific boundary from relevant committed flights
        # (not the full committed set, which may include far-past flights
        # whose IDs are not in wdf).
        try:
            solver_boundary, _ = classify_to_boundary(
                df, fsched, ct, freeze_horizon, lookahead_horizon,
                executed_flight_ids=eids & relevant_ids,
                runway_boundaries=abm, epoch_index=ei,
                seed=pkw.get("seed"))
        except ValueError:
            solver_boundary = ib  # fallback to full boundary
        sb = solver_boundary

        fb_used = False; p_etype = None; p_emsg = None
        sstatus = None; sobj = None; stime = 0.0; result = None

        try:
            result = get_schedule(wdf, policy, boundary=sb, fixed_schedule=fsched,
                                  time_limit=time_limit, **pkw)
            if result is not None:
                sstatus = result["status"]; sobj = result["objective"]
                stime = result.get("solve_time", 0.0)
        except Exception as ex:
            p_etype = type(ex).__name__; p_emsg = str(ex); result = None

        if result is None and fallback_policy is not None:
            fb_used = True; any_fallback = True; effective_fallback_policy = fallback_policy
            try:
                result = get_schedule(wdf, fallback_policy, boundary=sb,
                                      fixed_schedule=fsched, time_limit=time_limit)
                if result is not None:
                    reason = f"{p_etype}: {p_emsg}" if p_etype else "returned None"
                    sstatus = f"{result['status']} (fallback from {policy}: {reason})"
                    sobj = result["objective"]; stime = result.get("solve_time", 0.0)
            except Exception as ex:
                fe_type = type(ex).__name__; fe_msg = str(ex)
                elog.append({"epoch": ei, "epoch_start": ct, "epoch_end": le,
                    "freeze_end": fe, "n_flexible": len(flex), "n_fixed": len(cs),
                    "solver_status": f"FAILED: primary {policy} ({p_etype}: {p_emsg}); fallback {fallback_policy} ({fe_type}: {fe_msg})",
                    "objective": None, "solve_time": stime, "fallback": True,
                    "validation_errors": []})
                return _fail(df, policy, epochs, elog,
                    f"Both primary ({policy}) and fallback ({fallback_policy}) failed at epoch {ei}: primary={p_etype}: {p_emsg}; fallback={fe_type}: {fe_msg}", cs, es)

        if result is None:
            reason = f"{p_etype}: {p_emsg}" if p_etype else "returned None/infeasible"
            elog.append({"epoch": ei, "epoch_start": ct, "epoch_end": le,
                "freeze_end": fe, "n_flexible": len(flex), "n_fixed": len(cs),
                "solver_status": f"FAILED ({policy}): {reason}",
                "objective": None, "solve_time": stime, "fallback": False,
                "validation_errors": []})
            return _fail(df, policy, epochs, elog,
                f"Solver failed at epoch {ei} ({policy}): {reason}", cs, es)

        sol = result["schedule"]
        oerrs = verify_rolling_schedule(sol, wdf, boundary=sb, fixed_schedule=fsched)
        if oerrs:
            elog.append({"epoch": ei, "epoch_start": ct, "epoch_end": le,
                "freeze_end": fe, "n_flexible": len(flex), "n_fixed": len(cs),
                "solver_status": sstatus, "objective": sobj, "solve_time": stime,
                "fallback": fb_used, "validation_errors": oerrs})
            return _fail(df, policy, epochs, elog,
                f"Solver output verification failed at epoch {ei}: " + "; ".join(oerrs), cs, es)

        # Freeze: commit flexible flights with scheduled_time < freeze_end.
        nc = 0
        for _, row in sol.iterrows():
            fid = _np(row["id"])
            if fid in flex and float(row["scheduled_time"]) < fe:
                cs[fid] = _norm_rec(row.to_dict()); nc += 1

        # Build accepted schedule and reclassify -> POST-freeze state.
        asched = {}; asched.update(cs)
        for _, row in sol.iterrows():
            fid = _np(row["id"])
            if fid in flex and fid not in cs:
                asched[fid] = _norm_rec(row.to_dict())
            elif fid in cs:
                asched[fid] = _norm_rec(row.to_dict())
        adf = pd.DataFrame(list(asched.values()))

        try:
            pb, pp = classify_to_boundary(df, adf, ct, freeze_horizon,
                lookahead_horizon, executed_flight_ids=eids,
                runway_boundaries=abm, epoch_index=ei, seed=pkw.get("seed"))
        except ValueError as ex:
            return _fail(df, policy, epochs, elog,
                f"Post-freeze classification failed at epoch {ei}: {ex}", cs, es)

        irecs = _freeze_records(ssdf); orecls = _freeze_records(sol)
        emeta = {"rolling_step": float(rolling_step), "freeze_horizon": float(freeze_horizon),
                 "lookahead_horizon": float(lookahead_horizon),
                 "n_executed": len(pp[FlightStatus.EXECUTED]),
                 "n_committed": len(pp[FlightStatus.COMMITTED]),
                 "n_planned": len(pp[FlightStatus.PLANNED]),
                 "n_future": len(pp[FlightStatus.FUTURE]),
                 "n_unscheduled": len(pp[FlightStatus.UNSCHEDULED]),
                 "n_flexible": len(flex), "n_fixed": len(cs) - nc,
                 "objective": sobj, "solve_time": stime,
                 "fallback": fb_used, "new_committed": nc}

        epoch = EpochState(epoch_index=ei, epoch_start=float(ct), epoch_end=float(le),
            freeze_end=float(fe), lookahead_end=float(le), boundary_state=pb,
            flights_by_status={s: tuple(pp[s]) for s in FlightStatus if pp.get(s)},
            input_schedule_records=irecs, output_schedule_records=orecls,
            solver_status=sstatus, metadata=emeta)

        se = validate_epoch_state(epoch, input_ids=iids)
        if se:
            elog.append(_log(ei, ct, le, fe, pp, len(flex), len(cs)-nc, sstatus, sobj, stime, fb_used, se))
            return _fail(df, policy, epochs, elog, f"EpochState validation failed at epoch {ei}: " + "; ".join(se), cs, es)

        if epochs:
            pe = validate_epoch_progression(epochs[-1], epoch, rolling_step=rolling_step, freeze_horizon=freeze_horizon)
            if pe:
                elog.append(_log(ei, ct, le, fe, pp, len(flex), len(cs)-nc, sstatus, sobj, stime, fb_used, pe))
                return _fail(df, policy, epochs, elog, f"Epoch progression failed at epoch {ei}: " + "; ".join(pe), cs, es)
            te = validate_state_transition(prev_part, pp)
            if te:
                elog.append(_log(ei, ct, le, fe, pp, len(flex), len(cs)-nc, sstatus, sobj, stime, fb_used, te))
                return _fail(df, policy, epochs, elog, f"State transition failed at epoch {ei}: " + "; ".join(te), cs, es)

        epochs.append(epoch); prev_part = pp
        elog.append(_log(ei, ct, le, fe, pp, len(flex), len(cs)-nc, sstatus, sobj, stime, fb_used, []))
        ct += rolling_step; ei += 1

    # Build combined schedule.
    ar = {}; ar.update(es); ar.update(cs)
    sids = set(ar.keys()) | eids
    uns = iids - sids
    if uns:
        return _fail(df, policy, epochs, elog, f"Flights remained unscheduled: {sorted(uns)}", cs, es)

    combined = pd.DataFrame(list(ar.values()))
    if len(combined) > 0:
        combined = combined.sort_values("scheduled_time").reset_index(drop=True)

    # Fail-closed verification.
    violations = verify_rolling_schedule(combined, df, boundary=initial_boundary)
    cf = _to_df(cs)
    if cf is not None:
        fv = verify_rolling_schedule(combined, df, fixed_schedule=cf)
        for v in fv:
            if v not in violations: violations.append(v)

    if violations:
        return {"schedule": combined,
                "objective": round(float(combined["delay"].sum()), 1) if len(combined) > 0 else 0.0,
                "status": f"FAILED ({policy}): final verification: " + "; ".join(violations),
                "epochs": tuple(epochs),
                "epoch_log": pd.DataFrame(elog) if elog else pd.DataFrame(),
                "n_epochs": len(epochs), "violations": violations,
                "error": "; ".join(violations)}

    final_status = f"{effective_fallback_policy} (fallback from {policy})" if any_fallback else policy
    return {"schedule": combined,
            "objective": round(float(combined["delay"].sum()), 1) if len(combined) > 0 else 0.0,
            "status": final_status, "epochs": tuple(epochs),
            "epoch_log": pd.DataFrame(elog) if elog else pd.DataFrame(),
            "n_epochs": len(epochs), "violations": []}
