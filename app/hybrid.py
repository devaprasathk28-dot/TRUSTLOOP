"""TRUSTLOOP Hybrid Decision Arbiter.

Combines deterministic physical/sensor engineering rules with ML anomaly predictions.

Core Principles:
----------------
1. Safety Priority:
   Hard validation failures, hardware disconnect flags (-127C), power-on reset (85C),
   and physical limit bounds [-55C, 125C] are absolute physical invariants and
   CANNOT be overridden by ML.
2. Subtle Anomaly Assistance:
   ML assists in identifying subtle or early patterns:
   - Gradual sensor drift before gross threshold trip.
   - Thermal lockups / flatline behavior.
   - Distinction between single-sensor spikes (fault) vs concordant joint shifts (real event).
3. Corroboration & Disagreement Handling:
   - If ML predicts REAL_EVENT but evidence shows only a single sensor jumped with no
     corroboration, arbiter downgrades to UNCERTAIN.
   - If Rule Engine and ML conflict with high divergence, arbiter selects UNCERTAIN
     to prevent silent false confidence.
4. Rule-Only Graceful Fallback:
   - If model is missing, corrupt, or encounters an inference exception, the arbiter
     seamlessly preserves the deterministic rule outcome without interruption.
5. Auditability:
   - Records rule decision, ML prediction, confidence, calibration status, and arbiter
     reason in diagnostics for complete traceability.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
from typing import Any, Dict, List, Optional, Tuple

from app.anomaly import AnomalyDetector, AnomalyPrediction
from app.features import FeatureExtractor, FeatureVector
from app.model import ModelManager, ModelPrediction
from app.network_health import NetworkHealthAssessment, NetworkHealthMonitor
from app.temporal import TemporalAssessment, TemporalIntelligenceEngine
from app.reliability import (
    DS18B20_DISCONNECT_C,
    DS18B20_MAX_TEMP_C,
    DS18B20_MIN_TEMP_C,
    DS18B20_POWER_ON_RESET_C,
    Decision,
    ReliabilityAssessment,
    ReliabilityEngine,
)

logger = logging.getLogger("trustloop.hybrid")

CONFIDENCE_HIGH_THRESHOLD = 0.70
CONFIDENCE_MEDIUM_THRESHOLD = 0.50


@dataclass
class HybridAssessment:
    """Consolidated assessment combining deterministic rules and machine learning."""

    final_decision: Decision
    rule_decision: Decision
    rule_score: float
    ml_decision: Optional[str]
    ml_confidence: Optional[float]
    ml_is_calibrated: bool
    ml_latency_ms: Optional[float]
    model_version: Optional[str]
    arbiter_reason: str
    reasons: List[str]
    diagnostics: Dict[str, Any]
    is_advisory: bool = True
    anomaly_score: Optional[float] = None
    is_anomaly: Optional[bool] = None
    anomaly_status: Optional[str] = "UNAVAILABLE"
    anomaly_model_version: Optional[str] = None
    temporal_status: Optional[str] = "UNAVAILABLE"
    temporal_assessment: Optional[Dict[str, Any]] = None
    network_status: Optional[str] = "UNAVAILABLE"
    network_assessment: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        res = asdict(self)
        res["final_decision"] = self.final_decision.value
        res["rule_decision"] = self.rule_decision.value
        return res


class HybridArbiter:
    """Arbitrates between deterministic reliability rules, ML inference, and temporal/network health."""

    def __init__(
        self,
        reliability_engine: Optional[ReliabilityEngine] = None,
        feature_extractor: Optional[FeatureExtractor] = None,
        model_manager: Optional[ModelManager] = None,
        anomaly_detector: Optional[AnomalyDetector] = None,
        temporal_engine: Optional[TemporalIntelligenceEngine] = None,
        network_monitor: Optional[NetworkHealthMonitor] = None,
    ):
        self.reliability_engine = reliability_engine or ReliabilityEngine()
        self.feature_extractor = feature_extractor or FeatureExtractor()
        self.model_manager = model_manager or ModelManager.get_instance()
        self.anomaly_detector = anomaly_detector or AnomalyDetector.get_instance()
        self.temporal_engine = temporal_engine or TemporalIntelligenceEngine.get_instance()
        self.network_monitor = network_monitor or NetworkHealthMonitor.get_instance()

    def evaluate(
        self,
        payload: Dict[str, Any],
        received_timestamp: Optional[float] = None,
        rule_assessment: Optional[ReliabilityAssessment] = None,
    ) -> HybridAssessment:
        """Execute full hybrid evaluation pipeline."""
        # 1. Evaluate Deterministic Rules (if not already evaluated by caller)
        if rule_assessment is None:
            rule_assessment = self.reliability_engine.evaluate(
                payload, received_timestamp=received_timestamp
            )

        # 2. Extract Deterministic Features
        feature_vector = self.feature_extractor.extract_features(
            payload, received_timestamp=received_timestamp
        )

        # 3. Execute Supervised ML Inference (with fallback)
        ml_pred: ModelPrediction = self.model_manager.predict(feature_vector)

        # 4. Execute Unsupervised Anomaly Detection (with fallback)
        try:
            anomaly_pred: Optional[AnomalyPrediction] = self.anomaly_detector.predict(feature_vector)
        except Exception as exc:
            logger.warning("Anomaly detector exception: %s", exc)
            anomaly_pred = None

        # 5. Execute Modular Temporal Intelligence (with fallback)
        try:
            temporal_pred: Optional[TemporalAssessment] = self.temporal_engine.evaluate(
                payload, received_timestamp=received_timestamp
            )
        except Exception as exc:
            logger.warning("Temporal engine exception: %s", exc)
            temporal_pred = None

        # 6. Execute Dedicated Network Health Monitor (with fallback)
        try:
            network_pred: Optional[NetworkHealthAssessment] = self.network_monitor.evaluate(
                payload, received_timestamp=received_timestamp
            )
        except Exception as exc:
            logger.warning("Network monitor exception: %s", exc)
            network_pred = None

        # 7. Arbitrate
        return self._arbitrate(
            payload,
            rule_assessment,
            feature_vector,
            ml_pred,
            anomaly_pred,
            temporal_pred,
            network_pred,
        )

    def _arbitrate(
        self,
        payload: Dict[str, Any],
        rule_assessment: ReliabilityAssessment,
        features: FeatureVector,
        ml_pred: ModelPrediction,
        anomaly_pred: Optional[AnomalyPrediction] = None,
        temporal_pred: Optional[TemporalAssessment] = None,
        network_pred: Optional[NetworkHealthAssessment] = None,
    ) -> HybridAssessment:
        rule_dec = rule_assessment.decision
        rule_score = rule_assessment.reliability_score
        reasons = list(rule_assessment.reasons)

        diagnostics: Dict[str, Any] = {
            "rule_assessment": rule_assessment.to_dict(),
            "ml_prediction": ml_pred.to_dict(),
            "anomaly_prediction": anomaly_pred.to_dict() if anomaly_pred else None,
            "temporal_assessment": temporal_pred.to_dict() if temporal_pred else None,
            "network_assessment": network_pred.to_dict() if network_pred else None,
            "features_snapshot": {
                "diff_1_2_c": features.diff_1_2_c,
                "max_pairwise_diff_c": features.max_pairwise_diff_c,
                "rate_concordance": features.rate_concordance,
                "s1_flatline_indicator": features.s1_flatline_indicator,
                "s2_flatline_indicator": features.s2_flatline_indicator,
                "s3_flatline_indicator": features.s3_flatline_indicator,
                "drift_slope_max_c_s": features.drift_slope_max_c_s,
            },
        }

        # Include network health observations in reasons
        if network_pred and network_pred.reasons:
            for n_reason in network_pred.reasons:
                if n_reason not in reasons:
                    reasons.append(f"Network: {n_reason}")

        # Include temporal health observations in reasons
        if temporal_pred and temporal_pred.reasons:
            for t_reason in temporal_pred.reasons:
                if t_reason not in reasons:
                    reasons.append(f"Temporal: {t_reason}")

        def make_assessment(
            final_decision: Decision,
            arbiter_reason: str,
            rule_score_val: Optional[float] = None,
        ) -> HybridAssessment:
            is_model_loaded = (ml_pred.status == "LOADED")

            # Transport Health Integration:
            # If thermal sensors are nominal or ambiguous (NORMAL / UNCERTAIN) but transport health indicates active failure,
            # transition the categorical decision to NETWORK_FAULT.
            if final_decision in (Decision.NORMAL, Decision.UNCERTAIN) and network_pred is not None:
                has_active_transport_fault = (
                    network_pred.is_burst_loss
                    or network_pred.is_stale
                    or network_pred.is_duplicate
                    or network_pred.sequence_gap > 0
                    or network_pred.status in ("POOR", "STALE")
                )
                if has_active_transport_fault:
                    final_decision = Decision.NETWORK_FAULT
                    arbiter_reason = (
                        f"Network transport fault ({network_pred.status}): "
                        f"{'; '.join(network_pred.reasons) if network_pred.reasons else 'packet stream anomaly'}"
                    )
                    rule_score_val = min(rule_score if rule_score_val is None else rule_score_val, 80.0)

            return HybridAssessment(
                final_decision=final_decision,
                rule_decision=rule_dec,
                rule_score=rule_score if rule_score_val is None else rule_score_val,
                ml_decision=ml_pred.predicted_class if is_model_loaded else None,
                ml_confidence=ml_pred.confidence if is_model_loaded else None,
                ml_is_calibrated=ml_pred.is_calibrated if is_model_loaded else False,
                ml_latency_ms=ml_pred.inference_latency_ms if is_model_loaded else 0.0,
                model_version=ml_pred.model_version if is_model_loaded else None,
                arbiter_reason=arbiter_reason,
                reasons=list(reasons),
                diagnostics=diagnostics,
                anomaly_score=anomaly_pred.anomaly_score if anomaly_pred else None,
                is_anomaly=anomaly_pred.is_anomaly if anomaly_pred else None,
                anomaly_status=anomaly_pred.status if anomaly_pred else "UNAVAILABLE",
                anomaly_model_version=anomaly_pred.model_version if anomaly_pred else None,
                temporal_status=temporal_pred.status if temporal_pred else "UNAVAILABLE",
                temporal_assessment=temporal_pred.to_dict() if temporal_pred else None,
                network_status=network_pred.status if network_pred else "UNAVAILABLE",
                network_assessment=network_pred.to_dict() if network_pred else None,
            )

        # -------------------------------------------------------------
        # INVARIANT 1: Structural or Ingestion Failure
        # -------------------------------------------------------------
        if not isinstance(payload, dict) or not payload.get("node_id"):
            return make_assessment(
                final_decision=Decision.UNCERTAIN,
                arbiter_reason="Payload structural or identity failure",
            )

        # -------------------------------------------------------------
        # INVARIANT 2: Hardware Disconnect & Hard Range Limits
        # -------------------------------------------------------------
        # Check for explicit hardware fault flags or invalid temp ranges
        hardware_fault_detected = False
        hw_reasons: List[str] = []

        for i in (1, 2, 3):
            val_flag = payload.get(f"sensor_{i}_valid")
            temp = payload.get(f"sensor_{i}_c")
            if f"sensor_{i}_c" in payload or f"sensor_{i}_valid" in payload:
                if val_flag is False:
                    hardware_fault_detected = True
                    hw_reasons.append(f"Sensor {i} reported invalid hardware flag")
                if isinstance(temp, (int, float)):
                    if temp == DS18B20_DISCONNECT_C:
                        hardware_fault_detected = True
                        hw_reasons.append(f"Sensor {i} disconnected (-127C)")
                    elif temp == DS18B20_POWER_ON_RESET_C:
                        hardware_fault_detected = True
                        hw_reasons.append(f"Sensor {i} reset default (85C)")
                    elif not (DS18B20_MIN_TEMP_C <= temp <= DS18B20_MAX_TEMP_C):
                        hardware_fault_detected = True
                        hw_reasons.append(f"Sensor {i} out of physical limits ({temp}C)")

        if hardware_fault_detected:
            # Physical safety invariant: ML/Anomaly detector can NEVER overturn hardware faults
            reasons.extend(hw_reasons)
            return make_assessment(
                final_decision=Decision.SENSOR_FAULT,
                arbiter_reason="Hardware safety invariant enforced (hardware fault / limit violation)",
                rule_score_val=min(rule_score, 40.0),
            )

        # -------------------------------------------------------------
        # INVARIANT 3: Temporal Flatline Detection (Physical Sensor Lockup)
        # -------------------------------------------------------------
        # Zero sample variance across multiple historical steps indicates ADC register lockup.
        # Note: A genuine sensor lockup is unilateral (one sensor locked while peers differ).
        # If all active sensors are concordant within 0.60°C, joint steady-state reflects an ultra-stable thermal environment.
        if temporal_pred and temporal_pred.flatline_detected:
            num_active = int(features.num_valid_sensors)
            num_flat = len(temporal_pred.flatline_sensors)
            max_diff = features.max_pairwise_diff_c

            # Check if flatline readings are corroborated by ambient stability or peer agreement
            all_concordant = (max_diff is not None and max_diff <= 0.60)
            temps = {}
            for i in (1, 2, 3):
                t = payload.get(f"sensor_{i}_c")
                v = payload.get(f"sensor_{i}_valid")
                if v is not False and isinstance(t, (int, float)) and -55 <= t <= 125 and t != -127 and t != 85:
                    temps[f"sensor_{i}"] = float(t)

            has_corroboration = (num_active >= 3 and all_concordant)
            if not has_corroboration and num_active >= 3:
                flat_sensors = temporal_pred.flatline_sensors
                has_corroboration = all(
                    any(
                        s_other != s_flat and abs(temps[s_flat] - temps[s_other]) <= 0.60
                        for s_other in temps if s_other != s_flat
                    )
                    for s_flat in flat_sensors if s_flat in temps
                )

            if has_corroboration and rule_dec != Decision.SENSOR_FAULT:
                reasons.append("Multi-sensor concordance confirms stable ambient steady-state (symmetric or corroborated zero variance)")
            else:
                is_unilateral_lockup = (num_flat < num_active) or (max_diff is not None and max_diff > 0.60) or (rule_dec == Decision.SENSOR_FAULT)
                if is_unilateral_lockup:
                    reasons.append(f"Temporal analysis confirmed zero-variance flatline on {', '.join(temporal_pred.flatline_sensors)}")
                    return make_assessment(
                        final_decision=Decision.SENSOR_FAULT,
                        arbiter_reason=f"Confirmed SENSOR FAULT: Temporal zero-variance flatline detected on {', '.join(temporal_pred.flatline_sensors)}",
                        rule_score_val=min(rule_score, 45.0),
                    )

        # -------------------------------------------------------------
        # INVARIANT 4: Fallback when ML Model is Unavailable or Errored
        # -------------------------------------------------------------
        if ml_pred.status != "LOADED":
            # If temporal CUSUM flags drift during model fallback, alert as UNCERTAIN
            if temporal_pred and temporal_pred.drift_detected and rule_dec == Decision.NORMAL:
                reasons.append(f"Temporal CUSUM accumulation detected unilateral drift on {', '.join(temporal_pred.drift_sensors)}")
                return make_assessment(
                    final_decision=Decision.UNCERTAIN,
                    arbiter_reason=f"Uncertain: Temporal CUSUM accumulation detected unilateral drift on {', '.join(temporal_pred.drift_sensors)}",
                    rule_score_val=min(rule_score, 70.0),
                )
            return make_assessment(
                final_decision=rule_dec,
                arbiter_reason="Model unavailable; falling back to deterministic reliability rules",
            )

        # -------------------------------------------------------------
        # HYBRID FUSION: Combine Physical Rules with ML & Anomaly Detection
        # -------------------------------------------------------------
        ml_class = ml_pred.predicted_class
        conf = ml_pred.confidence

        # Case A: Both Rules and ML agree on NORMAL
        if rule_dec == Decision.NORMAL and ml_class == "NORMAL":
            # Safety rule: if anomaly detector flags strong novel divergence, escalate to UNCERTAIN
            if anomaly_pred and anomaly_pred.is_anomaly and anomaly_pred.anomaly_score >= 0.70:
                reasons.append(
                    f"Unsupervised anomaly detector flagged suspicious pattern outside baseline "
                    f"(score: {anomaly_pred.anomaly_score:.2f}, threshold: {anomaly_pred.threshold:.2f})"
                )
                return make_assessment(
                    final_decision=Decision.UNCERTAIN,
                    arbiter_reason=(
                        f"Uncertain: anomaly detector flagged unusual pattern outside learned baseline "
                        f"(score: {anomaly_pred.anomaly_score:.2f}); unclassified by supervised model"
                    ),
                    rule_score_val=min(rule_score, 75.0),
                )
            elif anomaly_pred and anomaly_pred.is_anomaly:
                reasons.append(f"Advisory: mild anomaly score ({anomaly_pred.anomaly_score:.2f}) observed")
                return make_assessment(
                    final_decision=Decision.NORMAL,
                    arbiter_reason="Concordant NORMAL: Rules and ML agree nominal operation (mild anomaly advisory)",
                )
            # If temporal CUSUM flags unilateral drift while rules and ML see nominal, escalate to UNCERTAIN
            elif temporal_pred and temporal_pred.drift_detected:
                reasons.append(f"Temporal CUSUM accumulation detected unilateral drift on {', '.join(temporal_pred.drift_sensors)}")
                return make_assessment(
                    final_decision=Decision.UNCERTAIN,
                    arbiter_reason=f"Uncertain: Temporal CUSUM accumulation detected unilateral drift on {', '.join(temporal_pred.drift_sensors)}",
                    rule_score_val=min(rule_score, 70.0),
                )
            else:
                return make_assessment(
                    final_decision=Decision.NORMAL,
                    arbiter_reason="Concordant NORMAL: Rules and ML agree nominal operation",
                )

        # Case B: ML detects Real Thermal Event
        if ml_class == "REAL_EVENT_STEP":
            # Genuine thermal events require active rate dynamics (|dx/dt| >= 0.15°C/s or temporal change-point)
            max_rate = features.max_abs_rate_c_s or 0.0
            temporal_concordance = temporal_pred.concordant_change_point if temporal_pred else False
            is_active_dynamics = (max_rate >= 0.15) or temporal_concordance
            concordance = features.rate_concordance

            if is_active_dynamics and ((concordance is not None and concordance > 0.60) or temporal_concordance):
                reasons.append("ML and temporal analysis corroborate concordant multi-sensor thermal event")
                return make_assessment(
                    final_decision=Decision.REAL_EVENT,
                    arbiter_reason="Corroborated REAL EVENT: Multi-sensor rate concordance confirmed",
                    rule_score_val=max(rule_score, 85.0),
                )
            else:
                # Check for steady-state benign ambient operation (e.g. HIGH_AMBIENT valid conditions)
                # When all sensors agree tightly (max_diff <= 0.60°C), temperature derivative is stationary
                # (s1_rate, s2_rate < 0.15°C/s), rules evaluate NORMAL, and no temporal drift or flatline is present:
                # The reading is NOT an uncorroborated transient event; it is nominal steady-state operation.
                max_diff = features.max_pairwise_diff_c
                rates_stationary = (
                    abs(features.s1_rate_c_s or 0.0) < 0.15
                    and abs(features.s2_rate_c_s or 0.0) < 0.15
                    and abs(features.s3_rate_c_s or 0.0) < 0.15
                )
                is_unilateral_flatline = bool(
                    temporal_pred
                    and temporal_pred.flatline_detected
                    and (
                        len(temporal_pred.flatline_sensors) < int(features.num_valid_sensors)
                        or (features.max_pairwise_diff_c is not None and features.max_pairwise_diff_c > 0.60)
                    )
                )
                no_temporal_anomalies = (
                    not temporal_pred
                    or (not temporal_pred.drift_detected and not is_unilateral_flatline)
                )
                if (
                    max_diff is not None
                    and max_diff <= 0.60
                    and rule_dec == Decision.NORMAL
                    and rates_stationary
                    and no_temporal_anomalies
                ):
                    reasons.append(
                        "Multi-sensor concordance confirms nominal steady-state ambient operation (ML event dismissed)"
                    )
                    return make_assessment(
                        final_decision=Decision.NORMAL,
                        arbiter_reason="Benign concordant steady-state: multi-sensor agreement confirms nominal ambient condition",
                        rule_score_val=rule_score,
                    )

                # Lack of multi-sensor corroboration: cannot prove real event
                reasons.append("ML proposed real event, but thermal concordance is uncorroborated")
                return make_assessment(
                    final_decision=Decision.UNCERTAIN,
                    arbiter_reason="Uncorroborated event; evidence ambiguous across sensor peers",
                    rule_score_val=min(rule_score, 60.0),
                )

        # Case C: ML detects Sensor Fault (Drift, Flatline, or Spike)
        if ml_class in ("SENSOR_FAULT_DRIFT", "SENSOR_FAULT_FLATLINE", "SENSOR_FAULT_SPIKE"):
            # Temporal guard 1: Flatline cannot be diagnosed without sufficient historical window
            if ml_class == "SENSOR_FAULT_FLATLINE" and (features.window_samples < 5 or features.window_duration_s < 10.0):
                reasons.append("ML proposed flatline, but window history is insufficient (<10s)")
                return make_assessment(
                    final_decision=rule_dec,
                    arbiter_reason="Flatline prediction rejected due to insufficient temporal history",
                )

            # Temporal guard 2: ML flatline rejected if temporal variance confirms active non-zero variance
            if ml_class == "SENSOR_FAULT_FLATLINE" and temporal_pred and not temporal_pred.flatline_detected:
                reasons.append("ML proposed flatline, but temporal variance confirms active non-zero signal")
                if network_pred and (network_pred.is_burst_loss or network_pred.is_stale or network_pred.sequence_gap > 0):
                    return make_assessment(
                        final_decision=Decision.NETWORK_FAULT,
                        arbiter_reason=f"Network transport fault ({network_pred.status}): ML flatline rejected via active temporal variance",
                    )
                else:
                    return make_assessment(
                        final_decision=Decision.NORMAL if rule_dec == Decision.NORMAL else Decision.UNCERTAIN,
                        arbiter_reason="ML flatline rejected: temporal sample variance confirms active signal",
                    )

            # Multi-Sensor Corroboration Check:
            # If all active sensors agree within concordance threshold (<= 2.0°C) and rule_dec is NORMAL:
            # A sensor fault is by definition UNILATERAL. If all sensors exhibit concordant drift or rate dynamics,
            # this represents a corroborated environmental thermal event, NOT a sensor hardware fault.
            max_diff = features.max_pairwise_diff_c
            is_multi_concordant = (
                max_diff is not None
                and max_diff <= 2.0
                and rule_dec == Decision.NORMAL
                and int(features.num_valid_sensors) >= 2
            )
            if is_multi_concordant:
                rates = [r for r in (features.s1_rate_c_s, features.s2_rate_c_s, features.s3_rate_c_s) if r is not None]
                has_active_dynamics = (
                    (features.max_abs_rate_c_s is not None and features.max_abs_rate_c_s >= 0.05)
                    or (temporal_pred and temporal_pred.concordant_change_point)
                    or (features.rate_concordance is not None and features.rate_concordance > 0.60)
                )
                same_direction = len(rates) >= 2 and (all(r > 0 for r in rates) or all(r < 0 for r in rates))

                if has_active_dynamics and (same_direction or (features.rate_concordance and features.rate_concordance > 0.60) or (temporal_pred and temporal_pred.concordant_change_point)):
                    reasons.append("Multi-sensor concordance confirms corroborated environmental thermal event")
                    return make_assessment(
                        final_decision=Decision.REAL_EVENT,
                        arbiter_reason="Corroborated REAL EVENT: Multi-sensor concordance confirmed across active channels",
                        rule_score_val=max(rule_score, 85.0),
                    )
                elif max_diff <= 0.60 and (not temporal_pred or not temporal_pred.drift_detected):
                    reasons.append("ML proposed fault, but multi-sensor concordance confirms benign operating temperature")
                    return make_assessment(
                        final_decision=Decision.NORMAL,
                        arbiter_reason="Benign concordant operation: multi-sensor thermal agreement confirms valid ambient temperature",
                    )
                else:
                    reasons.append(f"ML identified {ml_class} ({conf * 100:.1f}%) while rules evaluated {rule_dec.value}")
                    return make_assessment(
                        final_decision=Decision.UNCERTAIN,
                        arbiter_reason=f"Conflicting signals: ML predicted {ml_class} while deterministic rules evaluated {rule_dec.value}",
                        rule_score_val=min(rule_score, 75.0),
                    )

            if ml_class == "SENSOR_FAULT_SPIKE" and conf >= CONFIDENCE_HIGH_THRESHOLD:
                reasons.append(f"ML identified SENSOR_FAULT_SPIKE with confidence {conf * 100:.1f}%")
                return make_assessment(
                    final_decision=Decision.SENSOR_FAULT,
                    arbiter_reason="Confirmed SENSOR FAULT: ML identified SENSOR_FAULT_SPIKE",
                    rule_score_val=min(rule_score, 60.0),
                )

            if ml_class == "SENSOR_FAULT_DRIFT" and conf >= CONFIDENCE_HIGH_THRESHOLD:
                has_temporal_drift = bool(temporal_pred and temporal_pred.drift_detected)
                if rule_dec == Decision.SENSOR_FAULT:
                    drift_names = f" on {', '.join(temporal_pred.drift_sensors)}" if (temporal_pred and temporal_pred.drift_sensors) else ""
                    reasons.append(f"ML and deterministic rules confirmed sensor fault{drift_names}")
                    return make_assessment(
                        final_decision=Decision.SENSOR_FAULT,
                        arbiter_reason=f"Confirmed SENSOR FAULT: Hardware fault confirmed{drift_names}",
                        rule_score_val=min(rule_score, 65.0),
                    )
                elif has_temporal_drift:
                    # Step 3.5.5: Semantic separation of persistent unilateral thermal change from hardware failure.
                    # CUSUM establishes persistent change, NOT hardware malfunction.
                    drift_names = f" on {', '.join(temporal_pred.drift_sensors)}" if (temporal_pred and temporal_pred.drift_sensors) else ""
                    reasons.append(f"Temporal analysis confirmed persistent unilateral thermal change{drift_names} (sensor electrically healthy)")
                    diagnostics["unilateral_thermal_change"] = True
                    diagnostics["unilateral_drift_sensors"] = temporal_pred.drift_sensors if temporal_pred else []
                    return make_assessment(
                        final_decision=Decision.UNCERTAIN,
                        arbiter_reason=f"Uncertain: persistent unilateral thermal change confirmed{drift_names}; sensor is electrically healthy without independent fault evidence",
                        rule_score_val=min(rule_score, 70.0),
                    )

            if rule_dec == Decision.UNCERTAIN:
                # Unilateral divergence on a physically valid sensor without temporal drift confirmation:
                # Sensor is electrically functioning (valid CRC, within physical bounds, plausible rates),
                # but uncorroborated by peers. This represents an unexplained unilateral thermal divergence,
                # which must be evaluated as UNCERTAIN, NOT an unproven hardware SENSOR_FAULT.
                reasons.append(
                    f"Unilateral temperature divergence ({ml_class} suggested by ML, "
                    f"but sensor is electrically valid and physically plausible)"
                )
                return make_assessment(
                    final_decision=Decision.UNCERTAIN,
                    arbiter_reason=(
                        f"Uncertain: unilateral thermal divergence ({ml_class} proposed); "
                        f"sensor is electrically healthy but uncorroborated by peers"
                    ),
                    rule_score_val=min(rule_score, 70.0),
                )
            else:
                # Disagreement / Conflict: rules see NORMAL while ML sees fault, or confidence is moderate
                max_diff = features.max_pairwise_diff_c
                if max_diff is not None and max_diff <= 0.60 and rule_dec == Decision.NORMAL and (not temporal_pred or not temporal_pred.drift_detected):
                    reasons.append("ML proposed fault, but multi-sensor concordance confirms benign operating temperature")
                    return make_assessment(
                        final_decision=Decision.NORMAL,
                        arbiter_reason="Benign concordant operation: multi-sensor thermal agreement confirms valid ambient temperature",
                    )

                reasons.append(f"ML identified {ml_class} ({conf * 100:.1f}%) while rules evaluated {rule_dec.value}")
                return make_assessment(
                    final_decision=Decision.UNCERTAIN,
                    arbiter_reason=f"Conflicting signals: ML predicted {ml_class} while deterministic rules evaluated {rule_dec.value}",
                    rule_score_val=min(rule_score, 75.0),
                )

        # Case D: Rule engine detected fault or uncertainty, but ML predicted NORMAL
        if rule_dec != Decision.NORMAL and ml_class == "NORMAL":
            # Safety conservative: rules found rule violations or uncertainty; ML should not silence them
            reasons.append("ML predicted NORMAL but rule checks flagged physical discrepancy")
            return make_assessment(
                final_decision=Decision.UNCERTAIN,
                arbiter_reason="Conflicting signals: rule violation flagged while ML predicted normal",
                rule_score_val=min(rule_score, 70.0),
            )

        # Default Fallback
        return make_assessment(
            final_decision=rule_dec,
            arbiter_reason="Preserved rule decision; no high-confidence hybrid override",
        )
