"""
Phase 2A state model for rolling-horizon scheduling (repair pass).

Immutable data structures and pure functions for partitioning flights and
passing boundary state between rolling-horizon epochs.

Scope (Phase 2A):
  - Flight status enum + documented transitions.
  - Per-runway boundary dataclass (RunwayBoundary), deep-immutable.
  - Aggregate boundary dataclass (BoundaryState), deep-immutable + serializable.
  - Per-epoch container (EpochState), deep-immutable.
  - Pure classification function `classify_flights` with full input/schedule
    integrity checks.
  - Aggregate validators for `BoundaryState` and `EpochState`.
  - State-transition validator.
  - Epoch factory that validates the state it builds.

Out of scope (deferred to Phase 2B+):
  - calling any MILP/DES solver,
  - running DES per epoch,
  - the rolling-horizon control loop,
  - freeze/commit constraints inside the solver,
  - dashboard integration.

Contract references: docs/MODEL_CONTRACT.md (Section 3, 4).
`runway_release_time` is descriptive only (physical resource release time);
same-runway and cross-runway separations remain measured start-to-start
(MODEL_CONTRACT.md §2). The release time MUST NOT be used as a separation
reference.

EXECUTED semantics (per MODEL_CONTRACT.md §3): a flight is EXECUTED once it
has completed/released its runway operation (it has `actual_end` /
`runway_release_time`). In Phase 2A the classifier recognises a flight as
EXECUTED when its id is provided in `executed_flight_ids`; the controller
(Phase 2B/C) is responsible for only adding an id to that set once the DES
reports the runway release. A finer-grained IN_PROGRESS/STARTED state is
deferred to Phase 2C and is NOT introduced here.
"""

from __future__ import annotations

import copy
import enum
import json
import math
from dataclasses import dataclass, field, asdict, replace
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional, Sequence

import pandas as pd


# ─────────────────────────────────────────────────────────────────────────
# 1. NumPy scalar detection (optional dependency: import lazily, never hard)
# ─────────────────────────────────────────────────────────────────────────

def _is_numpy_scalar(v: Any) -> bool:
    np_type = getattr(__import__("numpy"), "generic", None)
    return np_type is not None and isinstance(v, np_type)


def _np_to_py(v: Any) -> Any:
    import numpy as np  # local import only
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.str_):
        return str(v)
    if isinstance(v, np.bytes_):
        return bytes(v)
    raise TypeError(f"Unsupported NumPy scalar type: {type(v).__name__}")


# ─────────────────────────────────────────────────────────────────────────
# 2. Recursive freeze / thaw + lossless JSON-safe conversion
# ─────────────────────────────────────────────────────────────────────────

class _FrozenDict(dict):
    """A dict subclass whose items cannot be added/changed/deleted.

    Used as the inner container for every dict stored inside an immutable
    snapshot, so recursive navigation cannot mutate the snapshot.
    """

    __slots__ = ()

    def _readonly(self, *a, **k):
        raise TypeError("FrozenDict is immutable")

    __setitem__ = _readonly
    __delitem__ = _readonly
    pop = _readonly
    popitem = _readonly
    clear = _readonly
    update = _readonly
    setdefault = _readonly

    def __hash__(self) -> int:  # type: ignore[override]
        return hash(tuple(sorted(self.items(), key=lambda kv: str(kv[0]))))


def _deep_freeze(v: Any) -> Any:
    """Recursively copy `v` into a deep-immutable structure.

    dict      -> _FrozenDict of frozen keys/values
    list/tuple-> tuple of frozen items
    set/frozenset -> frozenset of frozen items
    scalar    -> v (scalars are immutable; NumPy scalars are turned into
                 Python scalars so they cannot be mutated either)

    Idempotent: passing already-frozen data through `_deep_freeze` again
    yields an equivalent frozen structure (no nested mutation possible).
    """
    if isinstance(v, Mapping):
        return _FrozenDict({_deep_freeze(k): _deep_freeze(val)
                            for k, val in v.items()})
    if isinstance(v, (list, tuple)):
        return tuple(_deep_freeze(x) for x in v)
    if isinstance(v, (set, frozenset)):
        return frozenset(_deep_freeze(x) for x in v)
    if _is_numpy_scalar(v):
        return _np_to_py(v)
    return v


def _thaw(v: Any) -> Any:
    """Inverse of _deep_freeze: returns a plain mutable structure
    (dict / list / set, with NumPy scalars kept as Python scalars).

    Handles ANY Mapping (incl. _FrozenDict and plain dict) recursively so
    callers can pass a record straight in without first converting it to a
    plain dict. Always returns a fresh, independent, mutable structure.
    """
    if isinstance(v, Mapping):
        return {_thaw(k): _thaw(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_thaw(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return {_thaw(x) for x in v}
    return v


def _json_safe(v: Any) -> Any:
    """Recursively turn v into a JSON-encodable structure.

    Raises TypeError for types it cannot convert explicitly (never uses
    `default=str` to stringify silently). Supported:
      dict/list/tuple/set/frozenset -> recursive
      NumPy integer/floating/bool/str_ -> Python int/float/bool/str
      Enum -> .value
      str/int/float/bool/None -> as-is
      float NaN/inf -> raises ValueError (must not enter serialization)
    """
    # NumPy scalars (incl. np.str_) must be converted BEFORE the plain-str
    # check below, because np.str_ is a subclass of str and would slip
    # through as a numpy object otherwise.
    if _is_numpy_scalar(v):
        return _json_safe(_np_to_py(v))
    if v is None or isinstance(v, (str, bool)):
        return v
    if isinstance(v, enum.Enum):
        return v.value
    if isinstance(v, Mapping):
        return {_json_safe(k): _json_safe(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, (set, frozenset)):
        # JSON has no set; serialise sorted to keep stability.
        try:
            return sorted([_json_safe(x) for x in v],
                          key=lambda y: str(y))
        except TypeError:
            # Unorderable mixed types: fall back to str-keyed sort.
            return sorted([_json_safe(x) for x in v], key=lambda y: str(y))
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            raise ValueError(
                f"NaN/inf not allowed in JSON serialization: {v!r}")
        return float(v)
    raise TypeError(
        f"Unsupported type for JSON-safe conversion: {type(v).__name__}")


# ─────────────────────────────────────────────────────────────────────────
# 3. Flight status enum
# ─────────────────────────────────────────────────────────────────────────

class FlightStatus(enum.Enum):
    """Lifecycle states of a flight inside the rolling horizon.

    Transitions (documented; enforced by validators, not the enum):

        UNSCHEDULED ──schedule──▶ FUTURE
        FUTURE      ──enter lookahead──▶ PLANNED
        PLANNED     ──enter freeze──▶ COMMITTED
        COMMITTED   ──complete/release──▶ EXECUTED
        any (opt)   ──cancel──▶ CANCELLED  (not produced in Phase 2A)

    Irreversibility:
      EXECUTED is terminal — a flight that has released its runway never
      reverts to COMMITTED / PLANNED / FUTURE / UNSCHEDULED.
      COMMITTED within one epoch never becomes PLANNED / FUTURE /
      UNSCHEDULED / CANCELLED in the same epoch (it may become EXECUTED).
    """
    EXECUTED = "EXECUTED"
    COMMITTED = "COMMITTED"
    PLANNED = "PLANNED"
    FUTURE = "FUTURE"
    UNSCHEDULED = "UNSCHEDULED"
    CANCELLED = "CANCELLED"

    @classmethod
    def from_value(cls, v: str) -> "FlightStatus":
        if isinstance(v, FlightStatus):
            return v
        for s in cls:
            if s.value == v:
                return s
        raise ValueError(f"Unknown FlightStatus value: {v!r}")


ACTIVE_STATUSES = (
    FlightStatus.EXECUTED,
    FlightStatus.COMMITTED,
    FlightStatus.PLANNED,
    FlightStatus.FUTURE,
)


# ─────────────────────────────────────────────────────────────────────────
# 4. Per-runway boundary
# ─────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RunwayBoundary:
    """Final state of one runway at an epoch boundary.

    `last_actual_start` is the start-to-start separation reference for the
    next flight on this runway (MODEL_CONTRACT.md §2.1).
    `runway_release_time = last_actual_start + actual_ROT` is when the
    runway becomes physically free; descriptive only, must NOT be used as a
    separation reference.

    `is_empty()` returns True ONLY when ALL optional fields
    (last_flight_id, last_operation_type, last_recat, last_actual_start,
    runway_release_time) are None. A boundary carrying any field but no
    flight_id is NOT empty and the validator flags it.
    """
    runway: str
    last_flight_id: Optional[str] = None
    last_operation_type: Optional[str] = None
    last_recat: Optional[str] = None
    last_actual_start: Optional[float] = None
    runway_release_time: Optional[float] = None

    def is_empty(self) -> bool:
        return all(v is None for v in (
            self.last_flight_id,
            self.last_operation_type,
            self.last_recat,
            self.last_actual_start,
            self.runway_release_time,
        ))

    def to_dict(self) -> dict:
        # Every field goes through _json_safe so NumPy scalars become
        # Python int/float/bool, NaN/±inf raise ValueError, and unsupported
        # types raise TypeError. No `default=str` fallback anywhere.
        return {k: (_json_safe(v) if v is not None else None)
                for k, v in asdict(self).items()}

    @classmethod
    def empty(cls, runway: str) -> "RunwayBoundary":
        return cls(runway=runway)


# ─────────────────────────────────────────────────────────────────────────
# 5. Schedule record freezing
# ─────────────────────────────────────────────────────────────────────────

def _freeze_records(df: Optional[pd.DataFrame]) -> tuple:
    """Convert a DataFrame (or None) to a deep-immutable tuple of records."""
    if df is None or len(df) == 0:
        return tuple()
    out: list = []
    for _, row in df.iterrows():
        d: dict = {}
        for k, v in row.items():
            if _is_numpy_scalar(v):
                v = _np_to_py(v)
            d[k] = v
        out.append(_deep_freeze(d))
    return tuple(out)


# ─────────────────────────────────────────────────────────────────────────
# 6. Aggregate boundary state
# ─────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class BoundaryState:
    """Immutable snapshot of the rolling-horizon state at an epoch start.

    Deep immutability:
      - frozen dataclass at the outer layer,
      - runway_boundaries wrapped in MappingProxyType (read-only view),
      - executed/committed stored as frozenset,
      - pending_schedule_records stored as a tuple of _FrozenDict rows,
      - rng_state stored as a _FrozenDict (recursively frozen) when set.
      Mutating any inner dict/list (directly or via the source DataFrame
      after construction) cannot change this snapshot.
    """
    current_time: float
    epoch_index: int = 0
    runway_boundaries: Mapping[str, RunwayBoundary] = field(
        default_factory=lambda: {}
    )
    executed_flight_ids: frozenset[str] = frozenset()
    committed_flight_ids: frozenset[str] = frozenset()
    pending_schedule_records: tuple = field(default_factory=lambda: tuple())
    seed: Optional[int] = None
    rng_state: Optional[Any] = None  # deep-frozen dict when set

    def __post_init__(self) -> None:
        # Normalize runway_boundaries: accept RunwayBoundary instances as-is;
        # accept a Mapping (raw dict) by constructing a NEW RunwayBoundary
        # from a copy of its items (no alias to the caller's dict); reject
        # any other type with TypeError. Then wrap in MappingProxyType so
        # the outer map is also read-only.
        rb: dict[str, RunwayBoundary] = {}
        for key, val in self.runway_boundaries.items():
            if isinstance(val, RunwayBoundary):
                rb[key] = val
            elif isinstance(val, Mapping):
                rb[key] = RunwayBoundary(**dict(val))
            else:
                raise TypeError(
                    f"runway_boundaries[{key!r}] must be a RunwayBoundary "
                    f"or a Mapping, got {type(val).__name__}")
        object.__setattr__(self, "runway_boundaries",
                           MappingProxyType(rb))
        object.__setattr__(self, "executed_flight_ids",
                           frozenset(self.executed_flight_ids))
        object.__setattr__(self, "committed_flight_ids",
                           frozenset(self.committed_flight_ids))
        # Deep-freeze each pending record at the constructor so callers do
        # NOT need to pre-freeze. Raw mutable dicts/lists passed in become
        # immutable here, and later mutation of the caller's objects cannot
        # affect this snapshot.
        object.__setattr__(self, "pending_schedule_records",
                           tuple(_deep_freeze(rec)
                                 for rec in self.pending_schedule_records))
        if self.rng_state is not None:
            object.__setattr__(self, "rng_state",
                               _deep_freeze(self.rng_state))

    def runway_boundary(self, runway: str) -> RunwayBoundary:
        return self.runway_boundaries.get(
            runway, RunwayBoundary.empty(runway))

    def pending_dataframe(self) -> pd.DataFrame:
        """Reconstruct a fresh, independent DataFrame of non-executed
        scheduled flights (deep mutable copy, incl. nested dict/list in
        cells)."""
        if not self.pending_schedule_records:
            return pd.DataFrame()
        return pd.DataFrame([_thaw(r)
                             for r in self.pending_schedule_records])

    # ── Functional update ───────────────────────────────────────────────
    def with_executed(self, new_executed_ids: Iterable[str]) -> "BoundaryState":
        """Return a new BoundaryState where the given flight ids are moved
        into the executed set, removed from committed, and their records are
        dropped from `pending_schedule_records`. Runway boundary metadata is
        NOT updated here — recording release/ROT requires DES event data
        not available to this method. (Phase 2B/C will update
        `RunwayBoundary` separately.)
        """
        new_exec = frozenset(new_executed_ids)
        executed = self.executed_flight_ids | new_exec
        committed = self.committed_flight_ids - new_exec
        pending = tuple(r for r in self.pending_schedule_records
                        if r.get("id") not in executed)
        return replace(self,
                       executed_flight_ids=executed,
                       committed_flight_ids=committed,
                       pending_schedule_records=pending)

    # ── Serialization ────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {
            "current_time": _json_safe(self.current_time),
            "epoch_index": _json_safe(self.epoch_index),
            "runway_boundaries": {k: v.to_dict()
                                  for k, v in self.runway_boundaries.items()},
            "executed_flight_ids": sorted(self.executed_flight_ids),
            "committed_flight_ids": sorted(self.committed_flight_ids),
            "pending_schedule_records": [_json_safe(_thaw(r))
                                         for r in self.pending_schedule_records],
            "seed": _json_safe(self.seed),
            "rng_state": (_json_safe(_thaw(self.rng_state))
                          if self.rng_state is not None else None),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BoundaryState":
        rb = {}
        for k, v in (d.get("runway_boundaries") or {}).items():
            rb[k] = (v if isinstance(v, RunwayBoundary)
                     else RunwayBoundary(**dict(v)))
        rng_state = d.get("rng_state")
        return cls(
            current_time=d["current_time"],
            epoch_index=d.get("epoch_index", 0),
            runway_boundaries=rb,
            executed_flight_ids=frozenset(d.get("executed_flight_ids", [])),
            committed_flight_ids=frozenset(d.get("committed_flight_ids", [])),
            pending_schedule_records=tuple(d.get("pending_schedule_records",
                                                 [])),
            seed=d.get("seed"),
            rng_state=rng_state,
        )


# ─────────────────────────────────────────────────────────────────────────
# 7. Epoch state
# ─────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EpochState:
    """Immutable container describing one rolling-horizon epoch. The
    output_schedule_records and solver_status fields are placeholders
    (None) in Phase 2A; Phase 2B populates them after the solver runs.
    """
    epoch_index: int
    epoch_start: float
    epoch_end: float
    freeze_end: float
    lookahead_end: float
    boundary_state: BoundaryState
    flights_by_status: Mapping[FlightStatus, tuple] = field(
        default_factory=lambda: {}
    )
    input_schedule_records: tuple = field(default_factory=lambda: tuple())
    output_schedule_records: Optional[tuple] = None
    solver_status: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: {})

    def __post_init__(self) -> None:
        norm: dict = {}
        for k, v in self.flights_by_status.items():
            key = k if isinstance(k, FlightStatus) else FlightStatus.from_value(k)
            norm[key] = tuple(v)
        object.__setattr__(self, "flights_by_status",
                           MappingProxyType(norm))
        # Deep-freeze each input record at the constructor so callers do NOT
        # need to pre-freeze. Raw mutable dicts/lists passed in become
        # immutable here.
        object.__setattr__(self, "input_schedule_records",
                           tuple(_deep_freeze(rec)
                                 for rec in self.input_schedule_records))
        if self.output_schedule_records is not None:
            object.__setattr__(self, "output_schedule_records",
                               tuple(_deep_freeze(rec)
                                     for rec in self.output_schedule_records))
        # metadata is frozen recursively so inner dicts cannot be mutated.
        object.__setattr__(self, "metadata",
                           MappingProxyType(_deep_freeze(dict(self.metadata))))

    def flights_of(self, status: FlightStatus) -> tuple[str, ...]:
        return self.flights_by_status.get(status, tuple())

    def input_dataframe(self) -> pd.DataFrame:
        if not self.input_schedule_records:
            return pd.DataFrame()
        return pd.DataFrame([_thaw(r)
                             for r in self.input_schedule_records])

    def output_dataframe(self) -> Optional[pd.DataFrame]:
        if self.output_schedule_records is None:
            return None
        return pd.DataFrame([_thaw(r)
                             for r in self.output_schedule_records])

    # ── Serialization ────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {
            "epoch_index": _json_safe(self.epoch_index),
            "epoch_start": _json_safe(self.epoch_start),
            "epoch_end": _json_safe(self.epoch_end),
            "freeze_end": _json_safe(self.freeze_end),
            "lookahead_end": _json_safe(self.lookahead_end),
            "boundary_state": self.boundary_state.to_dict(),
            "flights_by_status": {
                k.value: [_json_safe(x) for x in v]
                for k, v in self.flights_by_status.items()
            },
            "input_schedule_records": [_json_safe(_thaw(r))
                                        for r in self.input_schedule_records],
            "output_schedule_records":
                ([_json_safe(_thaw(r))
                  for r in self.output_schedule_records]
                 if self.output_schedule_records is not None else None),
            "solver_status": _json_safe(self.solver_status),
            "metadata": _json_safe(_thaw(self.metadata)),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "EpochState":
        fbs = {}
        for k, v in (d.get("flights_by_status") or {}).items():
            fbs[FlightStatus.from_value(k)] = tuple(v)
        return cls(
            epoch_index=d["epoch_index"],
            epoch_start=d["epoch_start"],
            epoch_end=d["epoch_end"],
            freeze_end=d["freeze_end"],
            lookahead_end=d["lookahead_end"],
            boundary_state=BoundaryState.from_dict(d["boundary_state"]),
            flights_by_status=fbs,
            input_schedule_records=tuple(d.get("input_schedule_records", [])),
            output_schedule_records=(
                tuple(d["output_schedule_records"])
                if d.get("output_schedule_records") is not None else None
            ),
            solver_status=d.get("solver_status"),
            metadata=dict(d.get("metadata", {})),
        )


# ─────────────────────────────────────────────────────────────────────────
# 8. Input / schedule integrity checks
# ─────────────────────────────────────────────────────────────────────────

REQUIRED_DF_COLUMNS = (
    "id", "recat", "operation", "runway",
    "earliest", "target", "latest",
)
REQUIRED_SCHEDULE_COLUMNS = ("id", "scheduled_time")


def _check_required_columns(df: pd.DataFrame, required: Sequence[str],
                             name: str) -> list[str]:
    errs: list[str] = []
    missing = [c for c in required if c not in df.columns]
    if missing:
        errs.append(f"{name} missing required columns: {missing}")
    return errs


def _check_ids_no_duplicates(df: pd.DataFrame, name: str) -> list[str]:
    errs: list[str] = []
    if "id" not in df.columns:
        return errs
    dup = df[df.duplicated("id", keep=False)]["id"].tolist()
    if dup:
        errs.append(f"{name} has duplicate id(s): {sorted(set(dup))}")
    return errs


def _check_scheduled_time_valid(schedule_df: pd.DataFrame) -> list[str]:
    """Reject NaN, ±inf, or non-numeric scheduled_time values."""
    errs: list[str] = []
    if schedule_df is None or len(schedule_df) == 0:
        return errs
    if "scheduled_time" not in schedule_df.columns:
        return errs
    st = schedule_df["scheduled_time"]
    try:
        coerced = pd.to_numeric(st, errors="coerce")
    except Exception as e:  # noqa: BLE001
        errs.append(f"Cannot coerce scheduled_time to numeric: {e}")
        return errs
    bad_idx = coerced.isna() | coerced.isin([float("inf"), float("-inf")])
    if bad_idx.any():
        ids = schedule_df.loc[bad_idx, "id"].tolist() if "id" in schedule_df.columns else bad_idx.tolist()
        errs.append(
            f"scheduled_time has NaN/inf/non-numeric value(s) for id(s): {ids}")
    return errs


def validate_inputs(
    df: pd.DataFrame,
    schedule_df: Optional[pd.DataFrame] = None,
    executed_flight_ids: Optional[Iterable[str]] = None,
    committed_flight_ids: Optional[Iterable[str]] = None,
) -> list[str]:
    """Full integrity check on inputs BEFORE classification. Returns a list
    of human-readable error strings (empty list == valid)."""
    errs: list[str] = []
    if df is None or len(df) == 0:
        errs.append("input df is empty/None")
        return errs
    errs += _check_required_columns(df, REQUIRED_DF_COLUMNS, "input df")
    errs += _check_ids_no_duplicates(df, "input df")
    input_ids = set(df["id"]) if "id" in df.columns else set()

    if schedule_df is not None and len(schedule_df) > 0:
        errs += _check_required_columns(schedule_df, REQUIRED_SCHEDULE_COLUMNS,
                                        "schedule_df")
        errs += _check_ids_no_duplicates(schedule_df, "schedule_df")
        errs += _check_scheduled_time_valid(schedule_df)
        if "id" in schedule_df.columns:
            schedule_ids = set(schedule_df["id"])
            unknown_in_schedule = schedule_ids - input_ids
            if unknown_in_schedule:
                errs.append(
                    f"schedule_df contains id(s) not in input df: "
                    f"{sorted(unknown_in_schedule)}")

    if "id" in df.columns:
        if executed_flight_ids is not None:
            unk = set(executed_flight_ids) - input_ids
            if unk:
                errs.append(
                    f"executed_flight_ids contains id(s) not in input df: "
                    f"{sorted(unk)}")
        if committed_flight_ids is not None:
            unk = set(committed_flight_ids) - input_ids
            if unk:
                errs.append(
                    f"committed_flight_ids contains id(s) not in input df: "
                    f"{sorted(unk)}")
    return errs


# ─────────────────────────────────────────────────────────────────────────
# 9. Classification
# ─────────────────────────────────────────────────────────────────────────

def classify_flights(
    df: pd.DataFrame,
    schedule_df: Optional[pd.DataFrame],
    current_time: float,
    freeze_horizon: float,
    lookahead_horizon: float,
    executed_flight_ids: Optional[Iterable[str]] = None,
) -> dict[FlightStatus, list[str]]:
    """Partition flight ids into lifecycle states at `current_time`.

    Half-open intervals:
      freeze_end      = current_time + freeze_horizon
      lookahead_end   = current_time + lookahead_horizon
      committed : scheduled_time <  freeze_end
      planned   : freeze_end <= scheduled_time < lookahead_end
      future    : scheduled_time >= lookahead_end
      At exactly freeze_end    -> PLANNED.
      At exactly lookahead_end -> FUTURE.
      At exactly current_time  -> COMMITTED (when freeze_horizon > 0).

    Input/schedule integrity is validated UP FRONT; any violation raises
    ValueError with a joined message (no silent NaN->FUTURE, no unknown id).
    """
    errs = validate_inputs(df, schedule_df, executed_flight_ids)
    if errs:
        raise ValueError("Input validation failed: " + "; ".join(errs))

    if freeze_horizon < 0 or lookahead_horizon < 0:
        raise ValueError(
            "freeze_horizon and lookahead_horizon must be >= 0")
    if lookahead_horizon < freeze_horizon:
        raise ValueError(
            "lookahead_horizon must be >= freeze_horizon")

    input_ids = list(df["id"])
    executed = frozenset(executed_flight_ids or [])

    freeze_end = current_time + freeze_horizon
    lookahead_end = current_time + lookahead_horizon

    sched_time: dict[str, Optional[float]] = {fid: None for fid in input_ids}
    if schedule_df is not None and len(schedule_df) > 0:
        for _, row in schedule_df.iterrows():
            fid = row["id"]
            if fid in sched_time:
                sched_time[fid] = float(row["scheduled_time"])

    partition: dict[FlightStatus, list[str]] = {s: [] for s in FlightStatus}

    for fid in input_ids:
        if fid in executed:
            partition[FlightStatus.EXECUTED].append(fid)
            continue
        t_i = sched_time.get(fid)
        if t_i is None:
            partition[FlightStatus.UNSCHEDULED].append(fid)
            continue
        if t_i < freeze_end:
            partition[FlightStatus.COMMITTED].append(fid)
        elif t_i < lookahead_end:
            partition[FlightStatus.PLANNED].append(fid)
        else:
            partition[FlightStatus.FUTURE].append(fid)

    return partition


def classify_to_boundary(
    df: pd.DataFrame,
    schedule_df: Optional[pd.DataFrame],
    current_time: float,
    freeze_horizon: float,
    lookahead_horizon: float,
    executed_flight_ids: Optional[Iterable[str]] = None,
    runway_boundaries: Optional[Mapping[str, RunwayBoundary]] = None,
    epoch_index: int = 0,
    seed: Optional[int] = None,
) -> tuple[BoundaryState, dict[FlightStatus, list[str]]]:
    """Classify flights and build a BoundaryState from the partition."""
    partition = classify_flights(
        df, schedule_df, current_time, freeze_horizon, lookahead_horizon,
        executed_flight_ids=executed_flight_ids,
    )
    executed = frozenset(partition[FlightStatus.EXECUTED])
    committed = frozenset(partition[FlightStatus.COMMITTED])

    pending_records = tuple()
    if schedule_df is not None and len(schedule_df) > 0:
        pending_rows = []
        for _, row in schedule_df.iterrows():
            if row["id"] in executed:
                continue
            d = {}
            for k, v in row.items():
                if _is_numpy_scalar(v):
                    v = _np_to_py(v)
                d[k] = v
            pending_rows.append(_deep_freeze(d))
        pending_records = tuple(pending_rows)

    rb_map: dict[str, RunwayBoundary] = {}
    if runway_boundaries:
        for k, v in runway_boundaries.items():
            rb_map[k] = (v if isinstance(v, RunwayBoundary)
                         else RunwayBoundary(**dict(v)))
    boundary = BoundaryState(
        current_time=current_time,
        epoch_index=epoch_index,
        runway_boundaries=rb_map,
        executed_flight_ids=executed,
        committed_flight_ids=committed,
        pending_schedule_records=pending_records,
        seed=seed,
    )
    # Validate the state we just built; raise if inconsistent.
    state_errors = validate_boundary_state(boundary, input_ids=set(df["id"]))
    if state_errors:
        raise ValueError(
            "Built BoundaryState is inconsistent: "
            + "; ".join(state_errors))
    return boundary, partition


# ─────────────────────────────────────────────────────────────────────────
# 10. Validators
# ─────────────────────────────────────────────────────────────────────────

def validate_classification(
    df: pd.DataFrame,
    partition: Mapping[FlightStatus, Iterable[str]],
) -> list[str]:
    """Validate a flight partition against the input universe.

    Checks: duplicates within df; a flight in multiple states; duplicates
    within one state; missing ids; ids not in df; any CANCELLED.
    """
    errors: list[str] = []

    input_ids = list(df["id"]) if "id" in df.columns else []
    input_set = set(input_ids)
    if len(input_ids) != len(input_set):
        dupes = {x for x in input_ids if input_ids.count(x) > 1}
        errors.append(
            f"Duplicate flight id(s) in input df: {sorted(dupes)}")

    seen: dict[str, FlightStatus] = {}
    for status, ids in partition.items():
        ids_list = list(ids)
        for fid in ids_list:
            if fid in seen:
                errors.append(
                    f"Flight {fid!r} assigned to multiple states: "
                    f"prev={seen[fid].value} curr={status.value}")
            else:
                seen[fid] = status
        if len(ids_list) != len(set(ids_list)):
            dupes = sorted({x for x in ids_list if ids_list.count(x) > 1})
            errors.append(
                f"Duplicate flight id(s) within state {status.value}: {dupes}")

    partition_set = set(seen.keys())
    missing = input_set - partition_set
    extra = partition_set - input_set
    if missing:
        errors.append(
            f"Flights missing from partition (in df, not classified): "
            f"{sorted(missing)}")
    if extra:
        errors.append(
            f"Unknown flight id(s) in partition (not in df): "
            f"{sorted(extra)}")

    cancelled = partition.get(FlightStatus.CANCELLED, [])
    if cancelled:
        errors.append(
            f"CANCELLED state non-empty (Phase 2A never cancels): "
            f"{sorted(cancelled)}")
    return errors


def validate_runway_boundary(rb: RunwayBoundary) -> list[str]:
    """Validate a single runway boundary for physical consistency.

    Empty (all optional fields None) -> valid. Populated -> requires
    last_flight_id, last_actual_start, last_recat, last_operation_type.
    Any mismatch (fields set but last_flight_id None) is flagged with
    explicit field names. release >= actual_start is enforced.
    """
    errors: list[str] = []
    if rb.is_empty():
        return errors

    has_flight_id = rb.last_flight_id is not None
    if not has_flight_id:
        stray = [
            name for name, val in (
                ("last_recat", rb.last_recat),
                ("last_operation_type", rb.last_operation_type),
                ("last_actual_start", rb.last_actual_start),
                ("runway_release_time", rb.runway_release_time),
            ) if val is not None
        ]
        stray_str = ", ".join(stray) if stray else "(none)"
        errors.append(
            f"RunwayBoundary({rb.runway}) has fields set ({stray_str}) "
            f"but no last_flight_id (is_empty()=False)")

    if rb.last_flight_id is not None and rb.last_actual_start is None:
        errors.append(
            f"RunwayBoundary({rb.runway}) has last_flight_id "
            f"{rb.last_flight_id!r} but no last_actual_start")
    if rb.last_flight_id is not None and rb.last_recat is None:
        errors.append(
            f"RunwayBoundary({rb.runway}) missing last_recat "
            f"(needed for wake separation)")
    if rb.last_flight_id is not None and rb.last_operation_type is None:
        errors.append(
            f"RunwayBoundary({rb.runway}) missing last_operation_type "
            f"(needed for cross-runway separation)")
    if (rb.runway_release_time is not None
            and rb.last_actual_start is not None
            and rb.runway_release_time < rb.last_actual_start):
        errors.append(
            f"RunwayBoundary({rb.runway}) runway_release_time "
            f"({rb.runway_release_time}) < last_actual_start "
            f"({rb.last_actual_start}); release must be >= actual start")
    if rb.last_operation_type is not None and rb.last_operation_type not in ("ARR", "DEP"):
        errors.append(
            f"RunwayBoundary({rb.runway}) last_operation_type "
            f"{rb.last_operation_type!r} not in ('ARR','DEP')")
    return errors


def validate_boundary_state(
    boundary: BoundaryState,
    input_ids: Optional[set[str]] = None,
) -> list[str]:
    """Aggregate validator for a BoundaryState.

    Checks:
      - executed / committed disjoint,
      - pending records do not contain executed flight ids,
      - pending records have no duplicate ids,
      - every pending id is in `input_ids` (when provided),
      - runway_boundaries keys match RunwayBoundary.runway,
      - every non-empty RunwayBoundary passes validate_runway_boundary.
    """
    errors: list[str] = []

    exec_set = set(boundary.executed_flight_ids)
    comm_set = set(boundary.committed_flight_ids)
    overlap = exec_set & comm_set
    if overlap:
        errors.append(
            f"executed_flight_ids and committed_flight_ids overlap: "
            f"{sorted(overlap)}")

    pending_ids: list[str] = []
    for r in boundary.pending_schedule_records:
        if not isinstance(r, Mapping):
            errors.append(
                f"pending_schedule_records contains non-mapping entry: {r!r}")
            continue
        rid = r.get("id")
        if rid is None:
            errors.append(
                f"pending_schedule_records contains record missing 'id': {dict(r)}")  # noqa: C408
            continue
        pending_ids.append(rid)
        if rid in exec_set:
            errors.append(
                f"pending record for executed flight {rid!r} still present")

    if len(pending_ids) != len(set(pending_ids)):
        dup = sorted({x for x in pending_ids if pending_ids.count(x) > 1})
        errors.append(
            f"pending_schedule_records has duplicate id(s): {dup}")

    if input_ids is not None:
        unknown_pending = set(pending_ids) - input_ids
        if unknown_pending:
            errors.append(
                f"pending_schedule_records has id(s) not in input universe: "
                f"{sorted(unknown_pending)}")
        unknown_exec = exec_set - input_ids
        if unknown_exec:
            errors.append(
                f"executed_flight_ids has id(s) not in input universe: "
                f"{sorted(unknown_exec)}")
        unknown_comm = comm_set - input_ids
        if unknown_comm:
            errors.append(
                f"committed_flight_ids has id(s) not in input universe: "
                f"{sorted(unknown_comm)}")

    for key, rb in boundary.runway_boundaries.items():
        if not isinstance(rb, RunwayBoundary):
            errors.append(
                f"runway_boundaries[{key!r}] is not a RunwayBoundary: {rb!r}")
            continue
        if rb.runway != key:
            errors.append(
                f"runway_boundaries key {key!r} != RunwayBoundary.runway "
                f"{rb.runway!r}")
        errors += validate_runway_boundary(rb)
    return errors


def validate_epoch_state(epoch: EpochState,
                          input_ids: Optional[set[str]] = None) -> list[str]:
    """Aggregate validator for an EpochState.

    Checks:
      - epoch_start <= freeze_end <= lookahead_end == epoch_end,
      - boundary_state is valid (delegates to validate_boundary_state),
      - flights_by_status has no flight in multiple states and no duplicate
        id within one state,
      - CANCELLED bucket is empty in Phase 2A,
      - when `input_ids` is provided, the partition is an EXACT cover of
        input_ids (no missing, no unknown) — every input id appears exactly
        once and no partition id is outside the input universe,
      - boundary executed/committed sets match flights_by_status,
      - input_schedule_records has no duplicate id.
    """
    errors: list[str] = []
    if not (epoch.epoch_start <= epoch.freeze_end <= epoch.lookahead_end
            == epoch.epoch_end):
        errors.append(
            f"epoch time fields violate "
            f"epoch_start({epoch.epoch_start}) <= freeze_end({epoch.freeze_end})"
            f" <= lookahead_end({epoch.lookahead_end}) == epoch_end"
            f"({epoch.epoch_end})")

    errors += validate_boundary_state(epoch.boundary_state, input_ids=input_ids)

    # Partition integrity: multi-state and within-state duplicates.
    seen: dict[str, FlightStatus] = {}
    for status, ids in epoch.flights_by_status.items():
        ids_list = list(ids)
        for fid in ids_list:
            if fid in seen:
                errors.append(
                    f"flights_by_status: {fid!r} in multiple states "
                    f"({seen[fid].value}, {status.value})")
            else:
                seen[fid] = status
        if len(ids_list) != len(set(ids_list)):
            dup = sorted({x for x in ids_list if ids_list.count(x) > 1})
            errors.append(
                f"flights_by_status: duplicate id(s) within state "
                f"{status.value}: {dup}")

    # CANCELLED must be empty in Phase 2A.
    cancelled = epoch.flights_of(FlightStatus.CANCELLED)
    if cancelled:
        errors.append(
            f"flights_by_status: CANCELLED non-empty in Phase 2A: "
            f"{sorted(cancelled)}")

    # Exact-partition check against the input universe.
    if input_ids is not None:
        partition_set = set(seen.keys())
        missing = input_ids - partition_set
        unknown = partition_set - input_ids
        if missing:
            errors.append(
                f"flights_by_status: input id(s) missing from partition: "
                f"{sorted(missing)}")
        if unknown:
            errors.append(
                f"flights_by_status: partition contains id(s) not in input "
                f"universe: {sorted(unknown)}")
        # union(buckets) == input_ids is implied by no-missing + no-unknown
        # combined with no multi-state and no within-state duplicate above.

    # Boundary executed/committed must match the partition.
    part_exec = frozenset(epoch.flights_of(FlightStatus.EXECUTED))
    part_comm = frozenset(epoch.flights_of(FlightStatus.COMMITTED))
    if part_exec != epoch.boundary_state.executed_flight_ids:
        errors.append(
            f"flights_by_status EXECUTED {sorted(part_exec)} != "
            f"boundary executed {sorted(epoch.boundary_state.executed_flight_ids)}")
    if part_comm != epoch.boundary_state.committed_flight_ids:
        errors.append(
            f"flights_by_status COMMITTED {sorted(part_comm)} != "
            f"boundary committed {sorted(epoch.boundary_state.committed_flight_ids)}")

    # Input records: flag duplicate ids in input records.
    in_ids = [r.get("id") for r in epoch.input_schedule_records
              if isinstance(r, Mapping)]
    if len(in_ids) != len(set(in_ids)):
        dup = sorted({x for x in in_ids if in_ids.count(x) > 1})
        errors.append(f"input_schedule_records has duplicate id(s): {dup}")
    return errors


def validate_epoch_progression(
    prev_epoch: EpochState,
    curr_epoch: EpochState,
    rolling_step: Optional[float] = None,
    freeze_horizon: Optional[float] = None,
) -> list[str]:
    """Validate monotonic time flow between two consecutive epochs.

    Policy (NON-OVERLAP, simple model): `rolling_step` MUST be >=
    `freeze_horizon` so the next epoch never starts before the previous
    freeze slice ended. If `rolling_step` is provided we verify
    `curr_epoch.epoch_start >= prev_epoch.epoch_start + rolling_step - tol`.
    If `freeze_horizon` is also provided we verify
    `rolling_step >= freeze_horizon`. A rolling_step smaller than
    freeze_horizon would require a carry-over controller (overlapping freeze
    slices) which is NOT implemented in this phase and is rejected by
    `build_epoch_state`; this validator flags it as well.
    """
    errors: list[str] = []
    tol = 1e-9
    if curr_epoch.epoch_index <= prev_epoch.epoch_index:
        errors.append(
            f"Epoch index did not advance: prev={prev_epoch.epoch_index} "
            f"curr={curr_epoch.epoch_index}")
    if curr_epoch.epoch_start < prev_epoch.epoch_start - tol:
        errors.append(
            f"Epoch start went backward: prev={prev_epoch.epoch_start} "
            f"curr={curr_epoch.epoch_start}")
    if curr_epoch.epoch_end < prev_epoch.epoch_end - tol:
        errors.append(
            f"Epoch end went backward: prev={prev_epoch.epoch_end} "
            f"curr={curr_epoch.epoch_end}")
    if rolling_step is not None:
        expected = prev_epoch.epoch_start + rolling_step
        if curr_epoch.epoch_start + tol < expected:
            errors.append(
                f"Epoch start {curr_epoch.epoch_start} precedes "
                f"prev_start + rolling_step ({expected}); "
                f"rolling_step={rolling_step}")
    if rolling_step is not None and freeze_horizon is not None:
        if rolling_step + tol < freeze_horizon:
            errors.append(
                f"rolling_step ({rolling_step}) < freeze_horizon "
                f"({freeze_horizon}); next epoch would start before "
                f"previous freeze slice ends")
    return errors


def validate_state_transition(
    prev_partition: Mapping[FlightStatus, Iterable[str]],
    curr_partition: Mapping[FlightStatus, Iterable[str]],
) -> list[str]:
    """Validate state transitions between two consecutive epoch partitions.

    Rules:
      - EXECUTED in prev must remain EXECUTED in curr (terminal). A flight
        that 'disappears' from curr (in no bucket) or moves to another
        bucket is reported with its prev and new states.
      - COMMITTED in prev may only stay COMMITTED or become EXECUTED. Other
        targets (PLANNED, FUTURE, UNSCHEDULED, CANCELLED) are flagged.
      - The current partition is first checked for duplicate assignment
        (a flight in multiple buckets) BEFORE any transition conclusion is
        drawn, so ambiguous placements cannot mask violations.
    """
    errors: list[str] = []

    # 1. Internal consistency of current partition (duplicate assignment).
    placement: dict[str, list[FlightStatus]] = {}
    for status, ids in curr_partition.items():
        for fid in ids:
            placement.setdefault(fid, []).append(status)
    for fid, statuses in placement.items():
        if len(statuses) > 1:
            errors.append(
                f"Current partition: flight {fid!r} assigned to multiple "
                f"states: {[s.value for s in statuses]}")

    prev_exec = set(prev_partition.get(FlightStatus.EXECUTED, []))
    prev_comm = set(prev_partition.get(FlightStatus.COMMITTED, []))

    # 2. EXECUTED irreversibility.
    for fid in sorted(prev_exec):
        in_curr_exec = fid in curr_partition.get(FlightStatus.EXECUTED, [])
        if in_curr_exec:
            continue
        new_states = [s for s, ids in curr_partition.items() if fid in ids]
        if not new_states:
            errors.append(
                f"Flight {fid!r} was EXECUTED (prev) but is missing from "
                f"current partition (EXECUTED is terminal)")
        else:
            errors.append(
                f"Flight {fid!r} was EXECUTED (prev) but now in "
                f"{[s.value for s in new_states]} (EXECUTED must remain "
                f"EXECUTED)")

    # 3. COMMITTED may only stay COMMITTED or become EXECUTED.
    for fid in sorted(prev_comm):
        # Skip if it moved to EXECUTED (allowed).
        if fid in curr_partition.get(FlightStatus.EXECUTED, []):
            continue
        if fid in curr_partition.get(FlightStatus.COMMITTED, []):
            continue
        new_states = [s for s, ids in curr_partition.items() if fid in ids]
        if not new_states:
            errors.append(
                f"Flight {fid!r} was COMMITTED (prev) but is missing from "
                f"current partition (commitment must hold within the epoch)")
        else:
            errors.append(
                f"Flight {fid!r} was COMMITTED (prev) but now in "
                f"{[s.value for s in new_states]} (COMMITTED may only stay "
                f"COMMITTED or become EXECUTED)")
    return errors


# ─────────────────────────────────────────────────────────────────────────
# 11. Epoch factory
# ─────────────────────────────────────────────────────────────────────────

def build_epoch_state(
    df: pd.DataFrame,
    schedule_df: Optional[pd.DataFrame],
    epoch_index: int,
    epoch_start: float,
    freeze_horizon: float,
    lookahead_horizon: float,
    rolling_step: float,
    executed_flight_ids: Optional[Iterable[str]] = None,
    runway_boundaries: Optional[Mapping[str, RunwayBoundary]] = None,
    seed: Optional[int] = None,
) -> EpochState:
    """Construct an EpochState deterministically from inputs.

    Time bounds:
      epoch_end     = epoch_start + lookahead_horizon
      freeze_end    = epoch_start + freeze_horizon
      lookahead_end = epoch_end (= epoch_start + lookahead_horizon)

    rolling_step policy (NON-OVERLAP, simple model):
      rolling_step MUST be >= freeze_horizon. This guarantees the next epoch
      never starts before the previous freeze slice ends, so no flight can
      be simultaneously COMMITTED in epoch k and re-considered as PLANNED in
      epoch k+1. A rolling_step smaller than freeze_horizon would require a
      carry-over controller (to reconcile overlapping freeze slices) which
      is NOT implemented in this phase; the builder therefore rejects it.

    The built EpochState is validated via validate_epoch_state; any
    inconsistency raises ValueError (build cannot produce an invalid state).
    """
    errs = validate_inputs(df, schedule_df, executed_flight_ids)
    if errs:
        raise ValueError("Input validation failed: " + "; ".join(errs))
    if freeze_horizon < 0 or lookahead_horizon < 0:
        raise ValueError(
            "freeze_horizon/lookahead_horizon must be >= 0")
    if lookahead_horizon < freeze_horizon:
        raise ValueError(
            "lookahead_horizon must be >= freeze_horizon")
    if rolling_step <= 0:
        raise ValueError("rolling_step must be > 0")
    if rolling_step + 1e-9 < freeze_horizon:
        raise ValueError(
            f"rolling_step ({rolling_step}) must be >= freeze_horizon "
            f"({freeze_horizon}); overlapping freeze slices require a "
            f"carry-over controller not implemented in Phase 2A")

    boundary, partition = classify_to_boundary(
        df, schedule_df, epoch_start, freeze_horizon, lookahead_horizon,
        executed_flight_ids=executed_flight_ids,
        runway_boundaries=runway_boundaries,
        epoch_index=epoch_index,
        seed=seed,
    )

    epoch_end = epoch_start + lookahead_horizon
    freeze_end = epoch_start + freeze_horizon
    lookahead_end = epoch_end

    input_records = _freeze_records(schedule_df)

    metadata = {
        "rolling_step": float(rolling_step),
        "freeze_horizon": float(freeze_horizon),
        "lookahead_horizon": float(lookahead_horizon),
        "n_executed": len(partition[FlightStatus.EXECUTED]),
        "n_committed": len(partition[FlightStatus.COMMITTED]),
        "n_planned": len(partition[FlightStatus.PLANNED]),
        "n_future": len(partition[FlightStatus.FUTURE]),
        "n_unscheduled": len(partition[FlightStatus.UNSCHEDULED]),
    }

    epoch = EpochState(
        epoch_index=epoch_index,
        epoch_start=float(epoch_start),
        epoch_end=float(epoch_end),
        freeze_end=float(freeze_end),
        lookahead_end=float(lookahead_end),
        boundary_state=boundary,
        flights_by_status={
            s: tuple(partition[s]) for s in FlightStatus
            if partition.get(s)
        },
        input_schedule_records=input_records,
        output_schedule_records=None,
        solver_status=None,
        metadata=metadata,
    )
    state_errors = validate_epoch_state(epoch, input_ids=set(df["id"]))
    if state_errors:
        raise ValueError(
            "Built EpochState is inconsistent: " + "; ".join(state_errors))
    return epoch