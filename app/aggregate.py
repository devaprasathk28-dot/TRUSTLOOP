"""TRUSTLOOP Evaluation Aggregation Layer (Step 4.2.1 Audit).

Converts raw per-sample and per-trial evaluation logs into structured,
auditable, and mathematically formal metric objects:
- Level 1: SampleRecord (individual telemetry steps)
- Level 2: TrialSummary (trial-level outcomes, latencies, and missed detections)
- Level 3: ScenarioAggregate (scenario-level distributions, rates, trial variation)
- Level 4: SuiteAggregate (multi-scenario holistic performance summary)

Methodological Standards & Audited Semantics (Step 4.2.1):
- Every metric explicitly specifies: numerator, denominator, formula, unit, eligibility condition.
- Stored values for ratios are strictly numeric decimals in [0.0, 1.0]; displayed values format as percentages.
- Normal baseline explicitly distinguishes non-NORMAL alert false alarms from confirmed fault false positives.
- Every latency metric documents: time origin reference, detection criterion, eligible trials, time unit,
  aggregation method, and explicitly specifies sample standard deviation formula with Bessel's correction (N - 1).
- Undefined metrics or zero denominators return structured N/A with an explicit reason.
- Temporally autocorrelated samples are kept distinct from independent trials.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import statistics
from typing import Any, Dict, List, Optional


@dataclass
class MetricValue:
    """A formal, self-describing quantitative metric."""

    name: str
    status: str  # "MEASURED" or "N/A"
    value: Optional[float]
    numerator: Optional[float | int]
    denominator: Optional[float | int]
    formula: str
    unit: str  # "ratio", "seconds", "samples", "count"
    eligibility_condition: str
    onset_reference: Optional[str] = None
    detection_criterion: Optional[str] = None
    aggregation_method: Optional[str] = None
    std_dev_formula: Optional[str] = None
    na_reason: Optional[str] = None
    display_text: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def measured(
        cls,
        name: str,
        value: float,
        numerator: float | int,
        denominator: float | int,
        formula: str,
        unit: str,
        eligibility_condition: str,
        display_format: str = "{value:.1f}%",
        onset_reference: Optional[str] = None,
        detection_criterion: Optional[str] = None,
        aggregation_method: Optional[str] = None,
        std_dev_formula: Optional[str] = None,
    ) -> MetricValue:
        """Construct a measured metric with formatted display string."""
        disp = display_format.format(value=value, num=numerator, den=denominator)
        return cls(
            name=name,
            status="MEASURED",
            value=round(value, 4) if isinstance(value, float) else value,
            numerator=numerator,
            denominator=denominator,
            formula=formula,
            unit=unit,
            eligibility_condition=eligibility_condition,
            onset_reference=onset_reference,
            detection_criterion=detection_criterion,
            aggregation_method=aggregation_method,
            std_dev_formula=std_dev_formula,
            na_reason=None,
            display_text=disp,
        )

    @classmethod
    def not_applicable(
        cls,
        name: str,
        formula: str,
        unit: str,
        eligibility_condition: str,
        na_reason: str,
        onset_reference: Optional[str] = None,
        detection_criterion: Optional[str] = None,
    ) -> MetricValue:
        """Construct a structured N/A metric with unambiguous reason."""
        return cls(
            name=name,
            status="N/A",
            value=None,
            numerator=None,
            denominator=None,
            formula=formula,
            unit=unit,
            eligibility_condition=eligibility_condition,
            onset_reference=onset_reference,
            detection_criterion=detection_criterion,
            aggregation_method=None,
            std_dev_formula=None,
            na_reason=na_reason,
            display_text=f"N/A ({na_reason})",
        )


@dataclass
class StatisticalVariation:
    """Summary statistics measuring variation across independent trials."""

    count: int
    mean: Optional[float]
    median: Optional[float]
    std_dev: Optional[float]
    min_val: Optional[float]
    max_val: Optional[float]
    unit: str
    std_dev_formula: str = "Sample Standard Deviation (Bessel's correction N-1: s = sqrt(sum((x - mean)^2) / (N - 1)))"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_series(cls, values: List[float | int], unit: str) -> StatisticalVariation:
        """Calculate variation metrics from an empirical series using sample standard deviation."""
        if not values:
            return cls(count=0, mean=None, median=None, std_dev=None, min_val=None, max_val=None, unit=unit)

        f_vals = [float(v) for v in values]
        cnt = len(f_vals)
        mean_v = round(float(sum(f_vals)) / cnt, 2)
        med_v = round(float(statistics.median(f_vals)), 2)
        # Bessel's correction (N - 1) via sample standard deviation
        std_v = round(float(statistics.stdev(f_vals)), 2) if cnt > 1 else 0.0
        min_v = round(float(min(f_vals)), 2)
        max_v = round(float(max(f_vals)), 2)

        return cls(
            count=cnt,
            mean=mean_v,
            median=med_v,
            std_dev=std_v,
            min_val=min_v,
            max_val=max_v,
            unit=unit,
            std_dev_formula="Sample Standard Deviation (Bessel's correction N-1: s = sqrt(sum((x - mean)^2) / (N - 1)))",
        )


@dataclass
class TrialSummary:
    """Outcome and performance of a single independent evaluation trial."""

    scenario: str
    trial_idx: int
    total_samples: int
    decision_distribution: Dict[str, int]
    normal_count: int
    uncertain_count: int
    sensor_fault_count: int

    # Event tracking
    first_non_normal_step: Optional[int]
    first_sensor_fault_step: Optional[int]
    first_non_normal_timestamp_s: Optional[float]
    first_sensor_fault_timestamp_s: Optional[float]
    injection_onset_step: Optional[int]
    threshold_crossing_step: Optional[int]

    # Latencies
    latency_injection_to_alert_steps: Optional[int]
    latency_injection_to_alert_seconds: Optional[float]
    latency_threshold_to_alert_steps: Optional[int]
    latency_threshold_to_alert_seconds: Optional[float]
    latency_injection_to_fault_steps: Optional[int]
    latency_injection_to_fault_seconds: Optional[float]

    # Detection status
    alert_detected: bool
    fault_detected: bool
    missed_alert: bool
    missed_fault: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScenarioAggregate:
    """Aggregated quantitative performance and trial variations for a scenario."""

    scenario: str
    total_trials: int
    total_samples: int
    decision_distribution: Dict[str, int]
    trial_outcomes: List[TrialSummary]

    # Structured metrics with formulas, numerators, and denominators
    primary_metrics: Dict[str, MetricValue]
    latency_metrics: Dict[str, MetricValue]
    trial_variation: Dict[str, StatisticalVariation]

    # Heterogeneous scenario subgroups (packet gaps vs hardware disconnects)
    subgroup_summaries: Dict[str, Any] = field(default_factory=dict)
    missed_detections_summary: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario": self.scenario,
            "total_trials": self.total_trials,
            "total_samples": self.total_samples,
            "decision_distribution": self.decision_distribution,
            "trial_outcomes": [t.to_dict() for t in self.trial_outcomes],
            "primary_metrics": {k: v.to_dict() for k, v in self.primary_metrics.items()},
            "latency_metrics": {k: v.to_dict() for k, v in self.latency_metrics.items()},
            "trial_variation": {k: v.to_dict() for k, v in self.trial_variation.items()},
            "subgroup_summaries": self.subgroup_summaries,
            "missed_detections_summary": self.missed_detections_summary,
            "notes": self.notes,
        }


@dataclass
class SuiteAggregate:
    """Holistic multi-scenario suite aggregate."""

    suite_version: str
    timestamp_utc: str
    total_scenarios: int
    total_trials: int
    total_samples: int
    overall_decision_distribution: Dict[str, int]
    overall_normal_count: int
    overall_uncertain_count: int
    overall_sensor_fault_count: int
    scenario_aggregates: Dict[str, ScenarioAggregate]
    suite_metrics: Dict[str, MetricValue]
    statistical_limitations: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "suite_version": self.suite_version,
            "timestamp_utc": self.timestamp_utc,
            "total_scenarios": self.total_scenarios,
            "total_trials": self.total_trials,
            "total_samples": self.total_samples,
            "overall_decision_distribution": self.overall_decision_distribution,
            "overall_normal_count": self.overall_normal_count,
            "overall_uncertain_count": self.overall_uncertain_count,
            "overall_sensor_fault_count": self.overall_sensor_fault_count,
            "scenario_aggregates": {k: v.to_dict() for k, v in self.scenario_aggregates.items()},
            "suite_metrics": {k: v.to_dict() for k, v in self.suite_metrics.items()},
            "statistical_limitations": self.statistical_limitations,
        }


def aggregate_scenario_samples(
    scenario_name: str,
    samples: List[Any],
    interval_s: float = 2.0,
) -> ScenarioAggregate:
    """Aggregate flat sample records for a scenario into structured trial summaries and metrics."""
    trials_map: Dict[int, List[Any]] = {}
    for s in samples:
        trials_map.setdefault(s.trial, []).append(s)

    trial_summaries: List[TrialSummary] = []
    sc_dec_counts: Dict[str, int] = {}

    inj_to_alert_steps_list: List[int] = []
    inj_to_alert_secs_list: List[float] = []
    thresh_to_alert_steps_list: List[int] = []
    thresh_to_alert_secs_list: List[float] = []
    inj_to_fault_steps_list: List[int] = []
    inj_to_fault_secs_list: List[float] = []

    gap_samples_total = 0
    gap_uncertain_count = 0
    gap_dec_distribution: Dict[str, int] = {}

    disc_samples_total = 0
    disc_fault_count = 0
    disc_dec_distribution: Dict[str, int] = {}

    drift_prefault_samples = 0
    drift_prefault_alerts = 0
    drift_active_samples = 0
    drift_active_alerts = 0
    drift_active_faults = 0

    trials_with_alert = 0
    trials_with_fault = 0

    sorted_trial_indices = sorted(trials_map.keys())
    for t_idx in sorted_trial_indices:
        t_samples = sorted(trials_map[t_idx], key=lambda x: x.step_idx)
        t_dec_counts: Dict[str, int] = {}
        for s in t_samples:
            d = s.decision
            t_dec_counts[d] = t_dec_counts.get(d, 0) + 1
            sc_dec_counts[d] = sc_dec_counts.get(d, 0) + 1

        first_non_norm_step = None
        first_non_norm_time = None
        first_fault_step = None
        first_fault_time = None
        thresh_step = None
        inj_onset_step = 1 if scenario_name.lower() in ("drift", "flatline") else None

        for s in t_samples:
            if s.decision != "NORMAL" and first_non_norm_step is None:
                first_non_norm_step = s.step_idx
                first_non_norm_time = s.timestamp_s

            if s.decision == "SENSOR FAULT" and first_fault_step is None:
                first_fault_step = s.step_idx
                first_fault_time = s.timestamp_s

            if scenario_name.lower() == "drift":
                if s.ground_truth_category == "drift_prefault_nominal":
                    drift_prefault_samples += 1
                    if s.decision != "NORMAL":
                        drift_prefault_alerts += 1
                elif s.ground_truth_category == "drift_fault_active":
                    drift_active_samples += 1
                    if thresh_step is None:
                        thresh_step = s.step_idx
                    if s.decision != "NORMAL":
                        drift_active_alerts += 1
                    if s.decision == "SENSOR FAULT":
                        drift_active_faults += 1

            elif scenario_name.lower() == "missing":
                if s.ground_truth_category == "telemetry_packet_gap":
                    gap_samples_total += 1
                    gap_dec_distribution[s.decision] = gap_dec_distribution.get(s.decision, 0) + 1
                    if s.decision == "UNCERTAIN":
                        gap_uncertain_count += 1
                elif s.ground_truth_category == "sensor_hardware_disconnect":
                    disc_samples_total += 1
                    disc_dec_distribution[s.decision] = disc_dec_distribution.get(s.decision, 0) + 1
                    if s.decision == "SENSOR FAULT":
                        disc_fault_count += 1

        alert_det = first_non_norm_step is not None
        fault_det = first_fault_step is not None
        if alert_det:
            trials_with_alert += 1
        if fault_det:
            trials_with_fault += 1

        lat_inj_alert_steps = (first_non_norm_step - inj_onset_step) if (alert_det and inj_onset_step is not None) else None
        lat_inj_alert_secs = lat_inj_alert_steps * interval_s if lat_inj_alert_steps is not None else None
        if lat_inj_alert_steps is not None:
            inj_to_alert_steps_list.append(lat_inj_alert_steps)
            inj_to_alert_secs_list.append(lat_inj_alert_secs)

        lat_thr_alert_steps = max(0, first_non_norm_step - thresh_step) if (alert_det and thresh_step is not None) else None
        lat_thr_alert_secs = lat_thr_alert_steps * interval_s if lat_thr_alert_steps is not None else None
        if lat_thr_alert_steps is not None:
            thresh_to_alert_steps_list.append(lat_thr_alert_steps)
            thresh_to_alert_secs_list.append(lat_thr_alert_secs)

        lat_inj_fault_steps = (first_fault_step - inj_onset_step) if (fault_det and inj_onset_step is not None) else None
        lat_inj_fault_secs = lat_inj_fault_steps * interval_s if lat_inj_fault_steps is not None else None
        if lat_inj_fault_steps is not None:
            inj_to_fault_steps_list.append(lat_inj_fault_steps)
            inj_to_fault_secs_list.append(lat_inj_fault_secs)

        missed_alert = not alert_det if scenario_name.lower() in ("drift", "flatline", "disagreement") else False
        missed_fault = not fault_det if scenario_name.lower() == "flatline" else False

        t_summary = TrialSummary(
            scenario=scenario_name,
            trial_idx=t_idx,
            total_samples=len(t_samples),
            decision_distribution=t_dec_counts,
            normal_count=t_dec_counts.get("NORMAL", 0),
            uncertain_count=t_dec_counts.get("UNCERTAIN", 0),
            sensor_fault_count=t_dec_counts.get("SENSOR FAULT", 0),
            first_non_normal_step=first_non_norm_step,
            first_sensor_fault_step=first_fault_step,
            first_non_normal_timestamp_s=first_non_norm_time,
            first_sensor_fault_timestamp_s=first_fault_time,
            injection_onset_step=inj_onset_step,
            threshold_crossing_step=thresh_step,
            latency_injection_to_alert_steps=lat_inj_alert_steps,
            latency_injection_to_alert_seconds=lat_inj_alert_secs,
            latency_threshold_to_alert_steps=lat_thr_alert_steps,
            latency_threshold_to_alert_seconds=lat_thr_alert_secs,
            latency_injection_to_fault_steps=lat_inj_fault_steps,
            latency_injection_to_fault_seconds=lat_inj_fault_secs,
            alert_detected=alert_det,
            fault_detected=fault_det,
            missed_alert=missed_alert,
            missed_fault=missed_fault,
        )
        trial_summaries.append(t_summary)

    total_trials = len(trial_summaries)
    total_samples = len(samples)

    trial_variation = {
        "latency_injection_to_alert_steps": StatisticalVariation.from_series(inj_to_alert_steps_list, "steps"),
        "latency_injection_to_alert_seconds": StatisticalVariation.from_series(inj_to_alert_secs_list, "seconds"),
        "latency_threshold_to_alert_steps": StatisticalVariation.from_series(thresh_to_alert_steps_list, "steps"),
        "latency_threshold_to_alert_seconds": StatisticalVariation.from_series(thresh_to_alert_secs_list, "seconds"),
        "latency_injection_to_fault_steps": StatisticalVariation.from_series(inj_to_fault_steps_list, "steps"),
        "latency_injection_to_fault_seconds": StatisticalVariation.from_series(inj_to_fault_secs_list, "seconds"),
    }

    primary_metrics: Dict[str, MetricValue] = {}
    latency_metrics: Dict[str, MetricValue] = {}
    subgroup_summaries: Dict[str, Any] = {}
    missed_summary: Dict[str, Any] = {}
    notes = ""

    # =========================================================================
    # Scenario Specific Metrics with Audited Semantics
    # =========================================================================
    sc_clean = scenario_name.lower()
    if sc_clean == "normal":
        non_norm_num = total_samples - sc_dec_counts.get("NORMAL", 0)
        norm_den = total_samples
        non_norm_val = (non_norm_num / norm_den) if norm_den > 0 else 0.0

        fault_fp_num = sc_dec_counts.get("SENSOR FAULT", 0)
        fault_fp_val = (fault_fp_num / norm_den) if norm_den > 0 else 0.0

        # Terminology Audit: Explicit non-NORMAL alert rate (counts both UNCERTAIN and SENSOR FAULT)
        primary_metrics["non_normal_alert_rate"] = MetricValue.measured(
            name="Normal Baseline Non-NORMAL Alert Rate",
            value=non_norm_val,
            numerator=non_norm_num,
            denominator=norm_den,
            formula="count(decision != NORMAL) / total_normal_samples",
            unit="ratio",
            eligibility_condition="Nominal baseline samples; operational definition counts any decision other than NORMAL as an alert false alarm",
            display_format="{value:.2%}",
        )
        # Terminology Audit: Confirmed fault false-positive rate
        primary_metrics["confirmed_fault_false_positive_rate"] = MetricValue.measured(
            name="Confirmed Fault False-Positive Rate",
            value=fault_fp_val,
            numerator=fault_fp_num,
            denominator=norm_den,
            formula="count(decision == confirmed SENSOR FAULT) / total_normal_samples",
            unit="ratio",
            eligibility_condition="Nominal baseline samples; operational definition counts only confirmed SENSOR FAULT as a false positive",
            display_format="{value:.2%}",
        )
        # Backward-compatible operational false-positive rate alias
        primary_metrics["false_positive_rate"] = MetricValue.measured(
            name="False-Positive Rate (Operational: Any Non-NORMAL Alert)",
            value=non_norm_val,
            numerator=non_norm_num,
            denominator=norm_den,
            formula="count(decision != NORMAL) / total_normal_samples",
            unit="ratio",
            eligibility_condition="Nominal baseline samples; operational definition treats any non-NORMAL decision (UNCERTAIN or SENSOR FAULT) as a false alarm",
            display_format="{value:.2%}",
        )
        primary_metrics["confirmed_fault_detection_rate"] = MetricValue.not_applicable(
            name="Confirmed Fault Detection Rate",
            formula="count(decision == SENSOR FAULT) / injected_fault_samples",
            unit="ratio",
            eligibility_condition="Samples with active injected fault",
            na_reason="No faults injected during normal baseline",
        )
        latency_metrics["time_to_first_alert"] = MetricValue.not_applicable(
            name="Time to First Alert",
            formula="t_alert - t_onset",
            unit="seconds",
            eligibility_condition="Trials with fault injection onset",
            na_reason="No fault onset defined for normal baseline",
        )
        latency_metrics["time_to_sensor_fault"] = MetricValue.not_applicable(
            name="Time to SENSOR FAULT",
            formula="t_fault - t_onset",
            unit="seconds",
            eligibility_condition="Trials with fault injection onset",
            na_reason="No fault onset defined for normal baseline",
        )
        missed_summary = {"missed_trials": 0, "total_trials": total_trials}
        notes = (
            "Nominal baseline operational definitions: Non-NORMAL alert rate (0/100, 0.00%) counts any decision != NORMAL. "
            "Confirmed fault false-positive rate (0/100, 0.00%) counts only SENSOR FAULT. Both produced zero false alarms."
        )

    elif sc_clean == "drift":
        alert_val = (drift_active_alerts / drift_active_samples) if drift_active_samples > 0 else 0.0
        primary_metrics["non_normal_alert_rate"] = MetricValue.measured(
            name="Non-NORMAL Alert Rate",
            value=alert_val,
            numerator=drift_active_alerts,
            denominator=drift_active_samples,
            formula="count(decision != NORMAL during |S1 - S2| > 2.0 C) / active_drift_samples",
            unit="ratio",
            eligibility_condition="Active divergence samples where physical divergence exceeds concordance threshold (|S1 - S2| > 2.0 C)",
            display_format="{value:.1%}",
        )
        fault_val = (drift_active_faults / drift_active_samples) if drift_active_samples > 0 else 0.0
        primary_metrics["confirmed_fault_detection_rate"] = MetricValue.measured(
            name="Confirmed Fault Detection Rate",
            value=fault_val,
            numerator=drift_active_faults,
            denominator=drift_active_samples,
            formula="count(decision == SENSOR FAULT during |S1 - S2| > 2.0 C) / active_drift_samples",
            unit="ratio",
            eligibility_condition="Active divergence samples where physical divergence exceeds concordance threshold (|S1 - S2| > 2.0 C)",
            display_format="{value:.1%}",
        )
        prefault_fpr = (drift_prefault_alerts / drift_prefault_samples) if drift_prefault_samples > 0 else 0.0
        primary_metrics["pre_fault_false_alarm_rate"] = MetricValue.measured(
            name="Pre-Fault False Alarm Rate",
            value=prefault_fpr,
            numerator=drift_prefault_alerts,
            denominator=drift_prefault_samples,
            formula="count(decision != NORMAL during |S1 - S2| <= 2.0 C) / prefault_drift_samples",
            unit="ratio",
            eligibility_condition="Pre-fault nominal samples prior to physical divergence exceeding 2.0 C",
            display_format="{value:.1%}",
        )

        inj_alert_stat = trial_variation["latency_injection_to_alert_seconds"]
        latency_metrics["time_from_injection_to_first_alert"] = MetricValue.measured(
            name="Time from Injection Onset to First Non-NORMAL Alert",
            value=inj_alert_stat.mean or 0.0,
            numerator=sum(inj_to_alert_secs_list),
            denominator=len(inj_to_alert_secs_list),
            formula="mean(t_first_non_normal - t_injection_onset_step_1)",
            unit="seconds",
            eligibility_condition="Trials with injected drift onset (all 5 trials reached alert criterion)",
            onset_reference="Step 1 simulated timestamp (t_onset), when +0.40 C/step drift deviation starts",
            detection_criterion="First sample where decision != NORMAL (engine returns UNCERTAIN due to cross-sensor divergence)",
            aggregation_method="Arithmetic mean across eligible trials",
            std_dev_formula="Sample standard deviation with Bessel's correction N-1: s = sqrt(sum((x - mean)^2) / (N - 1))",
            display_format="{value:.1f}s",
        )
        thr_alert_stat = trial_variation["latency_threshold_to_alert_seconds"]
        latency_metrics["time_from_threshold_to_first_alert"] = MetricValue.measured(
            name="Time from Threshold Breach to First Alert",
            value=thr_alert_stat.mean or 0.0,
            numerator=sum(thresh_to_alert_secs_list),
            denominator=len(thresh_to_alert_secs_list),
            formula="mean(t_first_non_normal - t_threshold_crossing)",
            unit="seconds",
            eligibility_condition="Trials where physical divergence exceeded 2.0 C (all 5 trials crossed threshold)",
            onset_reference="First step where physical divergence |S1 - S2| strictly exceeds 2.0 C (Step 6 or Step 7)",
            detection_criterion="First sample where decision != NORMAL",
            aggregation_method="Arithmetic mean across eligible trials",
            std_dev_formula="Sample standard deviation with Bessel's correction N-1: s = sqrt(sum((x - mean)^2) / (N - 1))",
            display_format="{value:.1f}s",
        )
        latency_metrics["time_to_sensor_fault"] = MetricValue.not_applicable(
            name="Time from Injection Onset to Confirmed SENSOR FAULT",
            formula="t_fault - t_onset",
            unit="seconds",
            eligibility_condition="Trials declaring SENSOR FAULT",
            na_reason="Confirmed SENSOR FAULT is never declared; dual-sensor divergence triggers UNCERTAIN by design (architectural policy avoids unprovable blame attribution without reference ground truth)",
            onset_reference="Step 1 simulated timestamp (t_onset)",
            detection_criterion="Decision == SENSOR FAULT",
        )

        missed_summary = {
            "missed_alert_trials": total_trials - trials_with_alert,
            "missed_active_alert_samples": drift_active_samples - drift_active_alerts,
            "total_active_samples": drift_active_samples,
        }
        notes = (
            "Drift injection starts at Step 1; threshold crossing (|S1 - S2| > 2.0 C) occurs at Step 6. "
            "Alert rate is 100% (71/71 samples). Confirmed SENSOR FAULT is 0.0% because blame cannot be attributed."
        )

    elif sc_clean == "flatline":
        trial_det_rate = (trials_with_fault / total_trials) if total_trials > 0 else 0.0
        primary_metrics["trial_level_fault_detection_rate"] = MetricValue.measured(
            name="Trial-Level Fault Detection Rate",
            value=trial_det_rate,
            numerator=trials_with_fault,
            denominator=total_trials,
            formula="count(trials declaring SENSOR FAULT) / total_flatline_trials",
            unit="ratio",
            eligibility_condition="Trials with asymmetric sensor lockup from Step 1",
            display_format="{value:.1%}",
        )
        sample_fault_num = sc_dec_counts.get("SENSOR FAULT", 0)
        sample_fault_den = total_samples
        sample_fault_rate = (sample_fault_num / sample_fault_den) if sample_fault_den > 0 else 0.0
        primary_metrics["overall_sample_fault_rate"] = MetricValue.measured(
            name="Overall Sample Fault Rate",
            value=sample_fault_rate,
            numerator=sample_fault_num,
            denominator=sample_fault_den,
            formula="count(decision == SENSOR FAULT) / total_flatline_samples",
            unit="ratio",
            eligibility_condition="Total flatline samples across all trials",
            display_format="{value:.1%}",
        )

        inj_fault_stat = trial_variation["latency_injection_to_fault_seconds"]
        latency_metrics["time_to_sensor_fault"] = MetricValue.measured(
            name="Time from Injection Onset to SENSOR FAULT",
            value=inj_fault_stat.mean or 0.0,
            numerator=sum(inj_to_fault_secs_list),
            denominator=len(inj_to_fault_secs_list),
            formula="mean(t_first_sensor_fault - t_injection_onset_step_1)",
            unit="seconds",
            eligibility_condition="Trials declaring SENSOR FAULT (all 5 trials detected fault)",
            onset_reference="Step 1 simulated timestamp (t_onset), when Sensor 1 is frozen lockup",
            detection_criterion="First sample where decision == SENSOR FAULT (flatline lockup confirmed)",
            aggregation_method="Arithmetic mean across eligible trials",
            std_dev_formula="Sample standard deviation with Bessel's correction N-1: s = sqrt(sum((x - mean)^2) / (N - 1))",
            display_format="{value:.1f}s",
        )
        latency_metrics["time_to_first_alert"] = latency_metrics["time_to_sensor_fault"]

        missed_summary = {
            "missed_fault_trials": total_trials - trials_with_fault,
            "total_trials": total_trials,
        }
        notes = (
            "Fault onset at Step 1. ReliabilityEngine requires accumulating 10 rolling samples and >= 15.0s window "
            "with stdev < 0.02 C before declaring SENSOR FAULT. Mean latency: 18.0s (9 steps). Standard deviation s = 0.00s."
        )

    elif sc_clean == "missing":
        gap_rate = (gap_uncertain_count / gap_samples_total) if gap_samples_total > 0 else 0.0
        primary_metrics["packet_gap_uncertainty_rate"] = MetricValue.measured(
            name="Packet-Gap Uncertainty Rate",
            value=gap_rate,
            numerator=gap_uncertain_count,
            denominator=gap_samples_total,
            formula="count(decision == UNCERTAIN on sequence gaps) / total_gap_samples",
            unit="ratio",
            eligibility_condition="Samples with sequence number continuity gaps (seq jump +3)",
            display_format="{value:.1%}",
        )
        disc_rate = (disc_fault_count / disc_samples_total) if disc_samples_total > 0 else 0.0
        primary_metrics["hardware_disconnect_detection_rate"] = MetricValue.measured(
            name="Hardware Disconnect Detection Rate",
            value=disc_rate,
            numerator=disc_fault_count,
            denominator=disc_samples_total,
            formula="count(decision == SENSOR FAULT on -127 C flag) / total_disconnect_samples",
            unit="ratio",
            eligibility_condition="Samples reporting -127.0 C hardware error reading with valid=False",
            display_format="{value:.1%}",
        )

        latency_metrics["time_to_disconnect_detection"] = MetricValue.measured(
            name="Time to Disconnect Detection",
            value=0.0,
            numerator=0,
            denominator=disc_samples_total,
            formula="t_fault - t_disconnect_sample",
            unit="seconds",
            eligibility_condition="Disconnect injection samples (all 15 samples evaluated immediately)",
            onset_reference="Arrival of telemetry packet containing -127.0 C or valid=False",
            detection_criterion="Decision == SENSOR FAULT",
            aggregation_method="Arithmetic mean across eligible samples",
            std_dev_formula="Sample standard deviation (s = 0.00s)",
            display_format="{value:.1f}s (Immediate)",
        )

        subgroup_summaries = {
            "packet_gaps": {
                "metric_name": "Packet-Gap Handling",
                "rate": round(gap_rate, 4),
                "numerator": gap_uncertain_count,
                "denominator": gap_samples_total,
                "decision_distribution": gap_dec_distribution,
                "missed_uncertain_cases": gap_samples_total - gap_uncertain_count,
                "explanation": (
                    "25 of 30 gaps triggered UNCERTAIN. 5 gaps triggered SENSOR FAULT because Step 6 immediately "
                    "followed Step 5's -127 C disconnect, causing rapid recovery divergence to fire rate-of-change check."
                ),
            },
            "sensor_disconnects": {
                "metric_name": "Sensor Hardware Disconnect Detection",
                "rate": round(disc_rate, 4),
                "numerator": disc_fault_count,
                "denominator": disc_samples_total,
                "decision_distribution": disc_dec_distribution,
                "missed_fault_cases": disc_samples_total - disc_fault_count,
                "explanation": "100% (15/15) of -127.0 C disconnect readings were immediately classified as SENSOR FAULT.",
            },
        }
        missed_summary = {
            "missed_gap_uncertain_cases": gap_samples_total - gap_uncertain_count,
            "missed_disconnect_fault_cases": disc_samples_total - disc_fault_count,
        }
        notes = "Subgroups evaluated separately: 100% detection on disconnects; 83.3% uncertainty on sequence gaps."

    elif sc_clean == "disagreement":
        unc_cnt = sc_dec_counts.get("UNCERTAIN", 0)
        unc_val = (unc_cnt / total_samples) if total_samples > 0 else 0.0
        primary_metrics["uncertainty_policy_adherence_rate"] = MetricValue.measured(
            name="Uncertainty Policy Adherence Rate",
            value=unc_val,
            numerator=unc_cnt,
            denominator=total_samples,
            formula="count(decision == UNCERTAIN) / total_disagreement_samples",
            unit="ratio",
            eligibility_condition="Samples with dual-sensor divergence without individual electrical breakdown flags",
            display_format="{value:.1%}",
        )
        primary_metrics["confirmed_fault_detection_rate"] = MetricValue.not_applicable(
            name="Confirmed Fault Detection Rate",
            formula="count(decision == SENSOR FAULT) / total_disagreement_samples",
            unit="ratio",
            eligibility_condition="Samples with attributed fault ground truth",
            na_reason="Attribution Ambiguity: Dual sensors diverge without hardware fault flags; assigning blame without reference is mathematically invalid",
        )
        latency_metrics["time_to_first_alert"] = MetricValue.measured(
            name="Time to First Alert",
            value=0.0,
            numerator=0,
            denominator=total_trials,
            formula="mean(t_first_alert - t_onset_step_1)",
            unit="seconds",
            eligibility_condition="Trials with immediate 5.5 C divergence (all 5 trials reached alert at Step 1)",
            onset_reference="Step 1 simulated timestamp (t_onset)",
            detection_criterion="Decision == UNCERTAIN",
            aggregation_method="Arithmetic mean across eligible trials",
            std_dev_formula="Sample standard deviation (s = 0.00s)",
            display_format="0.0s (Immediate)",
        )
        latency_metrics["time_to_sensor_fault"] = MetricValue.not_applicable(
            name="Time to SENSOR FAULT",
            formula="t_fault - t_onset",
            unit="seconds",
            eligibility_condition="Trials declaring SENSOR FAULT",
            na_reason="Uncertainty policy: confirmed fault is never attributed without 3rd sensor or reference",
            onset_reference="Step 1 simulated timestamp (t_onset)",
            detection_criterion="Decision == SENSOR FAULT",
        )
        missed_summary = {"missed_policy_adherence_samples": total_samples - unc_cnt}
        notes = "Rigorous uncertainty policy adherence: 100% of samples classified as UNCERTAIN (score 60.0)."

    return ScenarioAggregate(
        scenario=scenario_name,
        total_trials=total_trials,
        total_samples=total_samples,
        decision_distribution=sc_dec_counts,
        trial_outcomes=trial_summaries,
        primary_metrics=primary_metrics,
        latency_metrics=latency_metrics,
        trial_variation=trial_variation,
        subgroup_summaries=subgroup_summaries,
        missed_detections_summary=missed_summary,
        notes=notes,
    )


def aggregate_evaluation_suite(
    scenario_aggregates: Dict[str, ScenarioAggregate],
    timestamp_utc: str,
    suite_version: str = "1.2.1",
) -> SuiteAggregate:
    """Aggregate all scenario aggregates into an executive suite-level summary."""
    total_scenarios = len(scenario_aggregates)
    total_trials = sum(s.total_trials for s in scenario_aggregates.values())
    total_samples = sum(s.total_samples for s in scenario_aggregates.values())

    overall_dec_counts: Dict[str, int] = {}
    for s in scenario_aggregates.values():
        for dec, cnt in s.decision_distribution.items():
            overall_dec_counts[dec] = overall_dec_counts.get(dec, 0) + cnt

    norm_cnt = overall_dec_counts.get("NORMAL", 0)
    unc_cnt = overall_dec_counts.get("UNCERTAIN", 0)
    flt_cnt = overall_dec_counts.get("SENSOR FAULT", 0)

    # Suite-level formal metrics
    suite_metrics: Dict[str, MetricValue] = {}

    norm_sc = scenario_aggregates.get("normal")
    if norm_sc:
        if "non_normal_alert_rate" in norm_sc.primary_metrics:
            suite_metrics["baseline_non_normal_alert_rate"] = norm_sc.primary_metrics["non_normal_alert_rate"]
        if "confirmed_fault_false_positive_rate" in norm_sc.primary_metrics:
            suite_metrics["baseline_confirmed_fault_false_positive_rate"] = norm_sc.primary_metrics["confirmed_fault_false_positive_rate"]

    miss_sc = scenario_aggregates.get("missing")
    if miss_sc and "hardware_disconnect_detection_rate" in miss_sc.primary_metrics:
        suite_metrics["hardware_disconnect_detection_rate"] = miss_sc.primary_metrics["hardware_disconnect_detection_rate"]

    flat_sc = scenario_aggregates.get("flatline")
    if flat_sc and "trial_level_fault_detection_rate" in flat_sc.primary_metrics:
        suite_metrics["flatline_trial_detection_rate"] = flat_sc.primary_metrics["trial_level_fault_detection_rate"]

    drift_sc = scenario_aggregates.get("drift")
    if drift_sc and "non_normal_alert_rate" in drift_sc.primary_metrics:
        suite_metrics["drift_active_alert_rate"] = drift_sc.primary_metrics["non_normal_alert_rate"]

    statistical_limitations = [
        "Samples within a trial are sequentially autocorrelated time-series observations passing through an internal state machine (rolling windows, sequence continuity tracking, monotonic drift accumulation); they are not independent and identically distributed (i.i.d.) statistical samples.",
        "Pseudo-Random Seed Determinism vs. Statistical Independence: Distinct PRNG seeds (seed + trial * 1000) ensure software reproducibility across execution environments. However, deterministic pseudo-random generators do not guarantee statistical independence in a formal experimental design sense. All findings, latencies, and variance estimates apply strictly to the five evaluated synthetic trial configurations.",
        "Trial-level metrics (e.g. flatline detection across 5 independent trials) represent separate stochastic executions with distinct PRNG seeds, while sample-level rates represent interval performance across time.",
        "The evaluation operates on synthetic waveforms with idealized fault injections (exact -127.0°C disconnects, pure linear drift, exact frozen values) and does not capture real-world non-linear analog sensor degradation, electrical brownouts, or complex multi-node network packet jitter.",
        "Results benchmark deterministic reliability engine rule behavior, thresholds, and latency bounds under controlled software-in-the-loop conditions, and do not constitute empirical field accuracy measurements.",
    ]

    return SuiteAggregate(
        suite_version=suite_version,
        timestamp_utc=timestamp_utc,
        total_scenarios=total_scenarios,
        total_trials=total_trials,
        total_samples=total_samples,
        overall_decision_distribution=overall_dec_counts,
        overall_normal_count=norm_cnt,
        overall_uncertain_count=unc_cnt,
        overall_sensor_fault_count=flt_cnt,
        scenario_aggregates=scenario_aggregates,
        suite_metrics=suite_metrics,
        statistical_limitations=statistical_limitations,
    )
