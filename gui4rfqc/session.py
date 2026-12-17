"""QC measurements, explicit review decisions, and reproducible exports."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import operator
import os
from pathlib import Path
import tempfile
from types import MappingProxyType
import uuid

import h5py
import numpy as np
import pandas as pd

from .core import (
    DEFAULT_PARAMS,
    EDITABLE_PARAMS,
    GROUP_METRICS,
    TRACE_FLAGS,
    TRACE_FLOATS,
    group_bins,
    pearson,
    rfqi,
    robust_stack,
    trace_metrics,
    validated_params,
)
from .data import METADATA_FIELDS, VERSIONS

SCHEMA_VERSION = 1
METRIC_DEFINITIONS = {
    "SNR1": "Radial pre-deconvolution 10 log10(RMS [0,50) / RMS [-60,-10)); dB.",
    "SNR2": "Radial pre-deconvolution 10 log10(RMS [0,10) / RMS [-11,-1)); dB.",
    "epsilon": "Final radial iterative-deconvolution residual squared energy divided by observed squared energy.",
    "F": "Radial deconvolution fit, 1 - epsilon.",
    "PKA": "Maximum absolute native radial RF sample in the closed focus window.",
    "AKA": "Mean absolute native radial RF sample in the closed focus window.",
    "type4": "Largest signed amplitude in the closed Type 4 gate is nonpositive.",
    "type5": "Absolute coda peak exceeds absolute reference peak. Reference gate is half-open; coda gate is closed.",
    "type5_diff_raw": "Type 5 coda absolute peak minus reference absolute peak.",
    "type5_growth": "Type 5 raw peak difference divided by focus PKA; same value as type5_diff.",
    "type6": "At least one full, closed Type 6 window has no zero crossing. Test native sample starts and exact scan endpoints.",
    "type6_longest_s": "Longest interval between zero/crossing events or scan boundaries; seconds.",
    "type6_windows": "Count of full Type 6 windows free of zeros, including the window endpoints.",
    "group": "Gaussian version, station, UTC event year, floor((BAZ mod 360)/BAZ bin width), floor(p/p bin width).",
    "SW_raw": "SEISPP RobustSNR weight calculated in the focus window on a common P-relative grid.",
    "SW": "Raw stack weight divided by the maximum active raw group weight.",
    "COR": "Signed, demeaned zero-lag Pearson correlation with the raw reference beam.",
    "RFQI_raw": "Equal mean of SW, COR and F when all exceed rfqi_tiny; zero for finite values at or below rfqi_tiny.",
    "RFQI": "RFQI_raw divided by its maximum in the active group; zero if all finite scores are zero.",
    "effective_n": "Squared sum of raw stack weights divided by their sum of squares.",
}
_IDENTITY_FIELDS = ("version", "network", "station", "location", "event_id", "band")
_BIN_FIELDS = ("year", "baz_bin", "p_bin")
_FIXED_COLUMNS = (
    *_IDENTITY_FIELDS,
    "time",
    *METADATA_FIELDS,
    *TRACE_FLOATS,
    *TRACE_FLAGS,
    "trace_status",
    "group",
    *_BIN_FIELDS,
)
_GROUP_COLUMNS = (
    "group",
    "version",
    "station",
    *_BIN_FIELDS,
    "baz_lo",
    "baz_hi",
    "p_lo",
    "p_hi",
    "n_total",
    "n_active",
    "n_excluded",
    "group_status",
    "group_warning",
    "reference_available",
    "effective_n",
    "converged",
    "iterations",
    "stack_delta",
    "dt_s",
)
_STAT_COLUMNS = (*GROUP_METRICS, "n_active", "group_status", "group_warning", "reference_available")
_STAT_RULES = set(GROUP_METRICS)
_OPERATORS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}
_RULE_COLUMNS = set((*METADATA_FIELDS, *TRACE_FLOATS, *TRACE_FLAGS, *GROUP_METRICS))


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def _json_value(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    try:
        write(Path(temporary))
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _write_json(path, obj):
    def write(temporary):
        with temporary.open("w", encoding="utf-8") as out:
            json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())

    _write_atomic(path, write)


@dataclass(frozen=True)
class Decision:
    state: str = "unreviewed"
    reason: str = ""
    source: str = ""
    rules: tuple[str, ...] = ()

    @property
    def override(self):
        """Legacy export flag for a manual acceptance; it is not a rule exemption."""
        return self.source == "manual" and self.state == "accepted"


@dataclass(frozen=True)
class Preview:
    hits: dict
    eligible_ids: tuple
    remaining: int
    rules: dict
    scope_ids: tuple
    stage: str
    owner: str
    revision: int
    matched_values: dict


@dataclass(frozen=True)
class Iteration:
    passes: tuple[Preview, ...]
    rejected_count: int
    reached_limit: bool


def _prepare(dataset, params):
    rows = []
    groups = {}
    for record in dataset.records.values():
        radial = record.components["R"]
        identity = {name: getattr(record, name) for name in _IDENTITY_FIELDS}
        values = {name: record.metadata.get(name, np.nan) for name in METADATA_FIELDS}
        event_time = record.metadata.get("time", "")
        bins = group_bins(event_time, values["baz"], values["p_s_per_km"], params)
        group = None
        if bins:
            group = json.dumps((record.version, record.station, *bins), separators=(",", ":"))
            groups.setdefault(group, []).append(record.id)
        rows.append(
            {
                "id": record.id,
                **identity,
                "time": event_time,
                **values,
                **trace_metrics(radial.times, radial.data, params),
                "group": group,
                **dict(zip(_BIN_FIELDS, bins or (np.nan,) * 3)),
            }
        )
    frame = pd.DataFrame(rows, columns=["id", *_FIXED_COLUMNS]).set_index("id")
    return frame, groups


def _aligned_focus(dataset, ids, window):
    """Interpolate valid native R grids onto the coarsest common P-relative grid."""
    traces = [dataset.records[record_id].components["R"] for record_id in ids]
    start = max(window[0], max(trace.start for trace in traces))
    stop = min(window[1], min(trace.start + (trace.size - 1) * trace.delta for trace in traces))
    step = max(trace.delta for trace in traces)
    if start - window[0] > step / 2 + 1e-6 or window[1] - stop > step / 2 + 1e-6 or stop - start < step:
        return None
    samples = int(np.floor((stop - start) / step + 1e-8)) + 1
    times = np.linspace(start, stop, samples)
    waveforms = np.array([np.interp(times, trace.times, trace.data) for trace in traces])
    return (times, waveforms) if np.isfinite(waveforms).all() else None


def _statistics(dataset, frame, membership, states, params):
    metrics = frame.copy()
    for name in GROUP_METRICS:
        metrics[name] = np.nan
    metrics["n_active"] = np.nan
    metrics["group_status"] = "invalid_group"
    metrics["group_warning"] = ""
    metrics["reference_available"] = False
    groups = []
    beams = {}
    for group, ids in membership.items():
        active = [
            record_id
            for record_id in ids
            if states[record_id].state != "rejected" and frame.at[record_id, "trace_status"] == "valid"
        ]
        n_active = len(active)
        version, station, *bins = json.loads(group)
        _, baz_bin, p_bin = bins
        baz_width, p_width = params["group_baz_width_deg"], params["group_slowness_width_s_per_km"]
        summary = {
            "group": group,
            "version": version,
            "station": station,
            **dict(zip(_BIN_FIELDS, bins)),
            "baz_lo": baz_bin * baz_width,
            "baz_hi": (baz_bin + 1) * baz_width,
            "p_lo": p_bin * p_width,
            "p_hi": (p_bin + 1) * p_width,
            "n_total": len(ids),
            "n_active": n_active,
            "n_excluded": len(ids) - n_active,
            "group_status": "too_few",
            "group_warning": "",
            "reference_available": False,
        }
        if n_active >= params["minimum_group_size"]:
            aligned = _aligned_focus(dataset, active, params["focus_window"])
            if aligned is None:
                summary["group_status"] = "no_common_time_grid"
            else:
                times, traces = aligned
                stack = robust_stack(times, traces, params)
                beams[group] = stack
                warnings = []
                if not stack.converged:
                    warnings.append("nonconverged")
                if stack.effective_n < 2:
                    warnings.append("weight_concentrated")
                summary["group_warning"] = "|".join(warnings)
                summary.update(
                    effective_n=stack.effective_n,
                    converged=stack.converged,
                    iterations=stack.iterations,
                    stack_delta=stack.delta,
                    dt_s=times[1] - times[0],
                )
                if not np.any(stack.normalized_beam) or np.ptp(stack.raw_beam) <= 0:
                    summary["group_status"] = "invalid_beam"
                else:
                    weights = stack.weights / stack.weights.max()
                    cor = pearson(traces, stack.raw_beam)
                    fit = frame.loc[active, "F"].to_numpy(dtype=float)
                    raw, score = rfqi(weights, cor, fit, params["rfqi_tiny"])
                    metrics.loc[active, list(GROUP_METRICS)] = np.column_stack(
                        (stack.weights, weights, cor, raw, score)
                    )
                    status = "low_sample" if n_active <= params["low_sample_group_maximum"] else "ready"
                    summary.update(group_status=status, reference_available=True)
        for name in ("n_active", "group_status", "group_warning", "reference_available"):
            metrics.loc[ids, name] = summary[name]
        groups.append(summary)
    summaries = pd.DataFrame(groups, columns=_GROUP_COLUMNS).set_index("group")
    summaries = summaries.astype(
        {"converged": "boolean", "iterations": float, "effective_n": float, "stack_delta": float, "dt_s": float}
    )
    return metrics, summaries, beams


def _rule_conditions(rules):
    conditions = {}
    for metric, condition in rules.items():
        if metric not in _RULE_COLUMNS:
            raise ValueError(f"Unknown QC metric: {metric}")
        if isinstance(condition, dict):
            if set(condition) - {"min", "max"}:
                raise ValueError(f"Use min and max bounds for {metric}")
            lo, hi = condition.get("min"), condition.get("max")
            if lo is not None and hi is not None and float(lo) > float(hi):
                raise ValueError(f"Minimum exceeds maximum for {metric}")
            pairs = [(op, boundary) for op, boundary in (("<", lo), (">", hi)) if boundary is not None]
        elif len(condition) == 2 and isinstance(condition[0], str):
            pairs = [condition]
        else:
            pairs = condition
        conditions[metric] = tuple((op, float(threshold)) for op, threshold in pairs)
        if any(op not in _OPERATORS or not np.isfinite(threshold) for op, threshold in conditions[metric]):
            raise ValueError(f"Invalid comparison for {metric}")
    return conditions


def _decision_dict(decision):
    return asdict(decision)


def _get_decision(values):
    state = values["state"]
    if state not in {"unreviewed", "accepted", "rejected"}:
        raise ValueError(f"Invalid saved review state: {state}")
    return Decision(state, values["reason"], values["source"], tuple(values["rules"]))


def _snapshot(preview):
    return {
        "rules": dict(preview.rules),
        "scope_ids": list(preview.scope_ids),
        "eligible_ids": list(preview.eligible_ids),
        "stage": preview.stage,
        "hits": dict(preview.hits),
        "remaining": preview.remaining,
        "matched_values": {rid: dict(values) for rid, values in preview.matched_values.items()},
    }


class Session:
    """The baseline is computed with default parameters and all valid R traces."""

    def __init__(self, dataset):
        self.dataset = dataset
        self._params = deepcopy(DEFAULT_PARAMS)
        self.gui_state = {}
        self.states = {record_id: Decision() for record_id in dataset.records}
        self._owner = uuid.uuid4().hex
        self._revision = 0
        self._commands = []
        self._cursor = 0
        self.history = []
        self._fixed, self._membership = _prepare(dataset, self._params)
        self._baseline_fixed, self._baseline_membership = self._fixed, self._membership
        self.baseline, self.baseline_groups, self.baseline_beams = _statistics(
            dataset, self._fixed, self._membership, self.states, self._params
        )
        self.metrics = self.baseline.copy()
        self.current_groups = self.baseline_groups.copy()
        self.current_beams = dict(self.baseline_beams)

    @property
    def params(self):
        return deepcopy(self._params)

    @property
    def can_undo(self):
        return self._cursor > 0

    @property
    def can_redo(self):
        return self._cursor < len(self._commands)

    def _ids(self, ids):
        if ids is None:
            return tuple(self.states)
        ids = (ids,) if isinstance(ids, str) else tuple(dict.fromkeys(ids))
        unknown = set(ids) - self.states.keys()
        if unknown:
            raise ValueError(f"Unknown RF ID: {next(iter(unknown))}")
        return ids

    def _refresh(self, regroup=False, affected=None, states=None):
        if regroup:
            if self._params == DEFAULT_PARAMS:
                self._fixed, self._membership = self._baseline_fixed, self._baseline_membership
            else:
                self._fixed, self._membership = _prepare(self.dataset, self._params)
        frame, membership = self._fixed, self._membership
        if affected is not None and not regroup:
            groups = dict.fromkeys(self._fixed.loc[list(affected), "group"].dropna())
            membership = {group: membership[group] for group in groups}
            if not membership:
                return
            frame = frame.loc[[rid for ids in membership.values() for rid in ids]]
        updated, summaries, beams = _statistics(
            self.dataset, frame, membership, self.states if states is None else states, self._params
        )
        if affected is None or regroup:
            self.metrics, self.current_groups, self.current_beams = updated, summaries, beams
        else:
            metrics, current_groups, current_beams = (
                self.metrics.copy(),
                self.current_groups.copy(),
                self.current_beams.copy(),
            )
            for column in _STAT_COLUMNS:
                metrics.loc[updated.index, column] = updated[column]
            for column in summaries.columns:
                current_groups.loc[summaries.index, column] = summaries[column]
            for group in membership:
                current_beams.pop(group, None)
            current_beams.update(beams)
            self.metrics, self.current_groups, self.current_beams = metrics, current_groups, current_beams

    def preview(self, rules, ids=None, *, stage="current"):
        if stage not in ("baseline", "current"):
            raise ValueError("Metric stage must be baseline or current")
        conditions = _rule_conditions(rules)
        frame = self.metrics if stage == "current" else self.baseline
        scope = self._ids(ids)
        active = [rid for rid in scope if self.states[rid].state != "rejected"]
        # A manual acceptance is a review state, not an exemption from later
        # rule checks: accepted traces must be re-evaluated as rules change.
        eligible = tuple(active)
        hits = {}
        values = {}
        for metric, pairs in conditions.items():
            column = pd.to_numeric(frame.loc[list(eligible), metric], errors="coerce")
            for op, threshold in pairs:
                matches = column.notna() & _OPERATORS[op](column, threshold)
                label = f"{metric} {op} {threshold:g}"
                for record_id, number in column[matches].items():
                    hits.setdefault(record_id, []).append(label)
                    values.setdefault(record_id, {})[metric] = _json_value(number)
        return Preview(
            MappingProxyType({rid: tuple(labels) for rid, labels in hits.items()}),
            eligible,
            len(active) - len(hits),
            MappingProxyType(conditions),
            scope,
            stage,
            self._owner,
            self._revision,
            MappingProxyType({rid: MappingProxyType(m) for rid, m in values.items()}),
        )

    def _commit(self, action, before, after, detail, params_before=None, params_after=None):
        command = {
            "id": uuid.uuid4().hex,
            "action": action,
            "timestamp": _timestamp(),
            "before": {rid: _decision_dict(state) for rid, state in before.items()},
            "after": {rid: _decision_dict(state) for rid, state in after.items()},
            "params_before": params_before,
            "params_after": params_after,
            "detail": detail,
        }
        self._commands[self._cursor :] = [command]
        self._cursor += 1
        self._revision += 1
        self.history.append(command)

    def _apply_hits(self, preview):
        updates = {rid: Decision("rejected", "; ".join(labels), "rules", labels) for rid, labels in preview.hits.items()}
        before = {rid: self.states[rid] for rid in updates}
        if updates:
            self.states.update(updates)
            self._refresh(affected=updates)
        return before, updates

    def apply(self, preview):
        self.dataset.check_sources()
        if preview.owner != self._owner or preview.revision != self._revision:
            raise ValueError("QC preview has expired. Generate a fresh preview before applying.")
        before, after = self._apply_hits(preview)
        if after:
            self._commit("apply_rules", before, after, _snapshot(preview))
        else:
            self._revision += 1
        return len(after)

    def iterate_stat(self, rules, ids=None, max_passes=100):
        self.dataset.check_sources()
        if set(rules) - _STAT_RULES or not 1 <= max_passes <= 100:
            raise ValueError("Use stack statistics and 1–100 passes for iterative review")
        ids = self._ids(ids)
        before = {}
        after = {}
        passes = []
        for _ in range(max_passes):
            preview = self.preview(rules, ids)
            passes.append(preview)
            if not preview.hits:
                break
            original, updates = self._apply_hits(preview)
            before.update(original)
            after.update(updates)
        limit = len(passes) == max_passes and bool(passes[-1].hits)
        if after:
            self._commit(
                "iterate_stat",
                before,
                after,
                {"passes": [_snapshot(p) for p in passes], "reached_limit": limit},
            )
        return Iteration(tuple(passes), len(after), limit)

    def set_state(self, ids, state, reason=""):
        self.dataset.check_sources()
        if state not in {"unreviewed", "accepted", "rejected"}:
            raise ValueError(f"Invalid review state: {state}")
        after = {}
        before = {}
        decision = Decision() if state == "unreviewed" else Decision(state, str(reason), "manual")
        for rid in self._ids(ids):
            original = self.states[rid]
            if original != decision:
                after[rid] = decision
                before[rid] = original
        if after:
            affected = tuple(rid for rid in after if (before[rid].state == "rejected") != (state == "rejected"))
            if affected:
                self._refresh(affected=affected, states=self.states | after)
            self.states.update(after)
            self._commit("manual_review", before, after, {"state": state, "reason": str(reason)})
        return len(after)

    def update_params(self, params):
        self.dataset.check_sources()
        updated = validated_params(params, self._params)
        if updated == self._params:
            return False
        before = self._params
        self._params = updated
        self._refresh(regroup=True)
        self._commit("update_params", {}, {}, {}, before, updated)
        return True

    def _replay(self, command, direction):
        changes = {rid: _get_decision(state) for rid, state in command[direction].items()}
        params = command[f"params_{direction}"]
        if params is not None:
            self._params = deepcopy(params)
        self._refresh(regroup=params is not None, affected=changes, states=self.states | changes)
        self.states.update(changes)
        self._revision += 1

    def undo(self):
        if not self.can_undo:
            return False
        self.dataset.check_sources()
        command = self._commands[self._cursor - 1]
        self._replay(command, "before")
        self._cursor -= 1
        self.history.append({"action": "undo", "command_id": command["id"], "timestamp": _timestamp()})
        return True

    def redo(self):
        if not self.can_redo:
            return False
        self.dataset.check_sources()
        command = self._commands[self._cursor]
        self._replay(command, "after")
        self._cursor += 1
        self.history.append({"action": "redo", "command_id": command["id"], "timestamp": _timestamp()})
        return True

    def _safe_output(self, path):
        path = Path(path).expanduser()
        resolved = path.resolve()
        root = self.dataset.root
        parent = root.parent if root.name in VERSIONS else root
        input_dirs = {(parent / version).resolve() for version in VERSIONS}
        is_rf_file = resolved.match("rf.*.h5") or resolved.match("info.*.csv")
        if (resolved.parent in input_dirs and is_rf_file) or str(resolved) in {
            source["path"] for source in self.dataset.sources
        }:
            raise ValueError(f"Output would overwrite an RF input: {path}")
        return path

    def save(self, path):
        self.dataset.check_sources()
        payload = {
            "schema_version": SCHEMA_VERSION,
            "input_fingerprint": self.dataset.fingerprint,
            "input_root": str(self.dataset.root),
            "sources": self.dataset.sources,
            "baseline_params": DEFAULT_PARAMS,
            "params": self._params,
            "states": {rid: _decision_dict(state) for rid, state in self.states.items()},
            "commands": self._commands,
            "cursor": self._cursor,
            "history": self.history,
            "gui_state": deepcopy(self.gui_state),
        }
        _write_json(self._safe_output(path), payload)

    @classmethod
    def load(cls, dataset, path):
        with Path(path).open(encoding="utf-8") as infile:
            payload = json.load(infile)
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported QC session format")
        if payload["input_fingerprint"] != dataset.fingerprint:
            raise ValueError("QC session inputs changed. Load the matching RF files or start a new session.")
        if dataset.records.keys() != payload["states"].keys():
            raise ValueError("QC session record identities do not match the loaded data")
        gui_state = payload.get("gui_state", {})
        if not isinstance(gui_state, dict):
            raise ValueError("Invalid saved QC interface state")
        session = cls(dataset)
        session.gui_state = gui_state
        session.states = {rid: _get_decision(state) for rid, state in payload["states"].items()}
        session._commands = payload["commands"]
        session._cursor = payload["cursor"]
        session.history = payload["history"]
        session._params = validated_params({key: payload["params"][key] for key in EDITABLE_PARAMS})
        regroup = session._params != DEFAULT_PARAMS
        if regroup or any(state.state == "rejected" for state in session.states.values()):
            session._refresh(regroup=regroup)
        return session

    def export(self, directory):
        self.dataset.check_sources()
        directory = Path(directory)
        paths = {
            name: self._safe_output(directory / name)
            for name in (
                "metrics.csv",
                "groups.csv",
                "membership.csv",
                "failures.csv",
                "beams.npz",
                "beams.json",
                "params.json",
                "summary.json",
                "session.json",
            )
        }
        current = self.metrics.copy()
        current["review_state"] = [self.states[rid].state for rid in current.index]
        current["review_reason"] = [self.states[rid].reason for rid in current.index]
        current["review_source"] = [self.states[rid].source for rid in current.index]
        current["review_override"] = [self.states[rid].override for rid in current.index]
        baseline_fields = ["group", *_BIN_FIELDS, *TRACE_FLOATS, *TRACE_FLAGS, "trace_status", *_STAT_COLUMNS]
        metrics = current.join(self.baseline[baseline_fields].add_prefix("baseline_"))
        membership = metrics[
            [*_IDENTITY_FIELDS, "baseline_group", "group", "review_state", "trace_status", "baseline_trace_status"]
        ].copy()
        membership["baseline_active"] = membership["baseline_group"].notna() & membership[
            "baseline_trace_status"
        ].eq("valid")
        membership["current_active"] = (
            membership["group"].notna()
            & membership["trace_status"].eq("valid")
            & membership["review_state"].ne("rejected")
        )
        membership["current_exclusion_reason"] = np.select(
            [
                membership["review_state"].eq("rejected"),
                membership["group"].isna(),
                membership["trace_status"].ne("valid"),
            ],
            [
                current["review_reason"].to_numpy(dtype=str),
                "invalid_group",
                membership["trace_status"].to_numpy(dtype=str),
            ],
            default="",
        )
        group_tables = pd.concat(
            {"baseline": self.baseline_groups, "current": self.current_groups},
            names=["stage", "group"],
        )
        failures = pd.DataFrame(
            self.dataset.failures,
            columns=["version", "ID", "network", "station", "location", "band", "status", "reason", "time"],
        )
        for name, table in (
            ("metrics.csv", metrics),
            ("groups.csv", group_tables),
            ("membership.csv", membership),
            ("failures.csv", failures),
        ):
            _write_atomic(paths[name], lambda path, t=table, n=name: t.to_csv(path, index=n != "failures.csv"))
        beam_arrays = {}
        beam_manifest = {}
        for stage, beams, membership_map in (
            ("baseline", self.baseline_beams, self._baseline_membership),
            ("current", self.current_beams, self._membership),
        ):
            for index, (group, stack) in enumerate(beams.items()):
                prefix = f"{stage}_{index}"
                for name in ("times", "raw_beam", "normalized_beam", "weights"):
                    beam_arrays[f"{prefix}_{name}"] = getattr(stack, name)
                stage_metrics = self.baseline if stage == "baseline" else self.metrics
                members = [
                    rid
                    for rid in membership_map[group]
                    if stage_metrics.at[rid, "trace_status"] == "valid"
                    and (stage == "baseline" or self.states[rid].state != "rejected")
                ]
                beam_manifest[prefix] = {
                    "group": group,
                    "stage": stage,
                    "weight_ids": members,
                    "iterations": stack.iterations,
                    "converged": stack.converged,
                    "effective_n": stack.effective_n,
                    "delta": _json_value(stack.delta),
                }

        def write_beams(path):
            with path.open("wb") as out:
                np.savez_compressed(out, **beam_arrays)

        _write_atomic(paths["beams.npz"], write_beams)
        _write_json(paths["beams.json"], beam_manifest)
        _write_json(
            paths["params.json"],
            {"baseline": DEFAULT_PARAMS, "current": self._params, "metric_definitions": METRIC_DEFINITIONS},
        )
        _write_json(paths["summary.json"], self.summary())
        self.save(paths["session.json"])
        return paths

    def summary(self):
        def describe(groups):
            return {
                "groups": len(groups),
                "usable_reference_beams": int(groups["reference_available"].sum()),
                "group_status": dict(Counter(groups["group_status"])),
                "nonconverged": int(groups["converged"].eq(False).sum()),
                "effective_n_lt_2": int(groups["effective_n"].lt(2).sum()),
            }

        counts = Counter(state.state for state in self.states.values())
        return {
            "input_fingerprint": self.dataset.fingerprint,
            "rf_records": len(self.states),
            "record_counts": dict(Counter(record.version for record in self.dataset.records.values())),
            "review_state": {name: counts[name] for name in ("unreviewed", "accepted", "rejected")},
            "input_failure_counts": dict(Counter(row["status"] for row in self.dataset.failures)),
            "baseline": describe(self.baseline_groups),
            "current": describe(self.current_groups),
        }

    def export_accepted(self, path):
        self.dataset.check_sources()
        path = self._safe_output(path)
        accepted = [self.dataset.records[rid] for rid, decision in self.states.items() if decision.state == "accepted"]
        by_source = {}
        for record in accepted:
            radial = record.components["R"]
            radial.check_source()
            by_source.setdefault(radial.source, []).append(record)

        def write(temporary):
            with h5py.File(temporary, "w") as out:
                out.attrs["input_fingerprint"] = self.dataset.fingerprint
                out.attrs["accepted_records"] = len(accepted)
                out.attrs["normalization"] = "none"
                out.attrs["file_format"] = "obspyh5"
                out.attrs["index"] = (
                    "waveforms/{network}.{station}.{location}/{event_id}/"
                    "{channel}_{starttime.datetime:%Y-%m-%dT%H:%M:%S.%f}"
                )
                for source, records in by_source.items():
                    with h5py.File(source, "r") as original:
                        for record in records:
                            for trace in record.components.values():
                                prefix, name = trace.h5_path.rsplit("/", 1)
                                group = out.require_group(record.version + prefix)
                                original.copy(trace.h5_path, group, name=name)
                    records[0].components["R"].check_source()

        _write_atomic(path, write)
        return len(accepted)
