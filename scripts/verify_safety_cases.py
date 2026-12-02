import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.features import FeatureExtractor
from app.hybrid import HybridArbiter
from app.model import ModelManager, ModelPrediction
from app.reliability import (
    DS18B20_DISCONNECT_C,
    Decision,
    ReliabilityAssessment,
    ReliabilityEngine,
)

print("=== TRUSTLOOP SECTION C: SAFETY & FAULT HANDLING AUDIT ===")

engine = ReliabilityEngine()
arbiter = HybridArbiter(reliability_engine=engine)
model_manager = ModelManager.get_instance()

results = {}

# 1. Normal, stable readings
engine.nodes.clear()
base_time = 1000.0
import math
for i in range(1, 15):
    amb = 25.0 + 0.15 * math.sin(i * 0.3)
    p = {
        "node_id": "test-safety-node",
        "seq": i,
        "uptime_ms": i * 2000,
        "sensor_1_c": round(amb + ((i * 7) % 5) * 0.02 - 0.04, 2),
        "sensor_1_valid": True,
        "sensor_2_c": round(amb + ((i * 11) % 5) * 0.02 - 0.04, 2),
        "sensor_2_valid": True,
        "sensor_3_c": round(amb + ((i * 13) % 5) * 0.02 - 0.04, 2),
        "sensor_3_valid": True,
    }
    h_res = arbiter.evaluate(p, received_timestamp=base_time + i * 2.0)
results["case_1_normal"] = (h_res.final_decision == Decision.NORMAL, h_res.final_decision.value, h_res.arbiter_reason)

# 2. Single-sensor spike (unilateral sudden jump)
p_spike = {
    "node_id": "test-safety-node",
    "seq": 16,
    "uptime_ms": 32000,
    "sensor_1_c": 35.5,  # sudden 10.5C spike on sensor 1 only
    "sensor_1_valid": True,
    "sensor_2_c": 25.1,
    "sensor_2_valid": True,
    "sensor_3_c": 25.08,
    "sensor_3_valid": True,
}
h_spike = arbiter.evaluate(p_spike, received_timestamp=base_time + 32.0)
# Should be SENSOR_FAULT or UNCERTAIN, NEVER NORMAL or REAL_EVENT
results["case_2_single_spike"] = (
    h_spike.final_decision in (Decision.SENSOR_FAULT, Decision.UNCERTAIN),
    h_spike.final_decision.value,
    h_spike.arbiter_reason,
)

# 3. Single-sensor flatline while others vary naturally
engine.nodes.clear()
base_time = 2000.0
for i in range(1, 15):
    p_flat = {
        "node_id": "test-safety-flat",
        "seq": i,
        "uptime_ms": i * 2000,
        "sensor_1_c": 25.0,  # Completely frozen
        "sensor_1_valid": True,
        "sensor_2_c": 25.0 + (i * 0.15),  # Varying by 2.1C
        "sensor_2_valid": True,
        "sensor_3_c": 25.0 + (i * 0.12),  # Varying by 1.6C
        "sensor_3_valid": True,
    }
    h_flat = arbiter.evaluate(p_flat, received_timestamp=base_time + i * 2.0)
results["case_3_flatline"] = (
    h_flat.final_decision in (Decision.SENSOR_FAULT, Decision.UNCERTAIN),
    h_flat.final_decision.value,
    h_flat.arbiter_reason,
)

# 4. Corroborated real event (all 3 sensors jump concordantly)
engine.nodes.clear()
base_time = 3000.0
for i in range(1, 10):
    p = {
        "node_id": "test-safety-event",
        "seq": i,
        "uptime_ms": i * 2000,
        "sensor_1_c": 25.0,
        "sensor_1_valid": True,
        "sensor_2_c": 25.05,
        "sensor_2_valid": True,
        "sensor_3_c": 25.02,
        "sensor_3_valid": True,
    }
    arbiter.evaluate(p, received_timestamp=base_time + i * 2.0)
# Concordant jump of +5.0C across all 3 sensors
p_event = {
    "node_id": "test-safety-event",
    "seq": 10,
    "uptime_ms": 20000,
    "sensor_1_c": 30.0,
    "sensor_1_valid": True,
    "sensor_2_c": 30.1,
    "sensor_2_valid": True,
    "sensor_3_c": 30.05,
    "sensor_3_valid": True,
}
h_event = arbiter.evaluate(p_event, received_timestamp=base_time + 20.0)
results["case_4_corroborated_event"] = (
    h_event.final_decision in (Decision.REAL_EVENT, Decision.UNCERTAIN),
    h_event.final_decision.value,
    h_event.arbiter_reason,
)

# 5. Missing / invalid physical readings (hardware disconnect: -127C)
engine.nodes.clear()
p_disconnect = {
    "node_id": "test-safety-disc",
    "seq": 1,
    "uptime_ms": 2000,
    "sensor_1_c": DS18B20_DISCONNECT_C,
    "sensor_1_valid": False,
    "sensor_2_c": 25.0,
    "sensor_2_valid": True,
}
h_disc = arbiter.evaluate(p_disconnect, received_timestamp=base_time)
results["case_5_hardware_disconnect"] = (
    h_disc.final_decision == Decision.SENSOR_FAULT,
    h_disc.final_decision.value,
    h_disc.arbiter_reason,
)

# 6. ML and Rule Disagreement: ML says NORMAL, but rule flags severe disagreement
# Verify that ML CANNOT override the rule violation!
class MockModelNormal:
    def predict(self, fv):
        return ModelPrediction(
            predicted_class="NORMAL",
            predicted_label=0,
            probabilities={"NORMAL": 0.99},
            confidence=0.99,
            is_calibrated=True,
            model_version="mock",
            inference_latency_ms=0.5,
            status="LOADED",
        )

arbiter_mock_conflict = HybridArbiter(
    reliability_engine=ReliabilityEngine(),
    model_manager=MockModelNormal(),
)
p_conflict = {
    "node_id": "test-conflict-node",
    "seq": 1,
    "uptime_ms": 2000,
    "sensor_1_c": 25.0,
    "sensor_1_valid": True,
    "sensor_2_c": 35.0,  # 10.0C divergence (gross disagreement)
    "sensor_2_valid": True,
}
h_conflict = arbiter_mock_conflict.evaluate(p_conflict, received_timestamp=base_time)
# Arbiter must downgrade to UNCERTAIN and refuse to declare NORMAL despite 99% ML confidence
results["case_6_ml_rule_conflict"] = (
    h_conflict.final_decision == Decision.UNCERTAIN,
    h_conflict.final_decision.value,
    h_conflict.arbiter_reason,
)

# 7. Sequence gap or stale telemetry (interrupted continuity)
engine.nodes.clear()
p_init = {
    "node_id": "test-stale-node",
    "seq": 1,
    "uptime_ms": 2000,
    "sensor_1_c": 25.0,
    "sensor_1_valid": True,
    "sensor_2_c": 25.0,
    "sensor_2_valid": True,
}
arbiter.evaluate(p_init, received_timestamp=1000.0)
# Gap of 100 seconds (50x expected interval)
p_stale = {
    "node_id": "test-stale-node",
    "seq": 50,  # Sequence jumped by 49
    "uptime_ms": 102000,
    "sensor_1_c": 25.0,
    "sensor_1_valid": True,
    "sensor_2_c": 25.0,
    "sensor_2_valid": True,
}
h_stale = arbiter.evaluate(p_stale, received_timestamp=1100.0)
results["case_7_continuity_gap"] = (
    h_stale.final_decision == Decision.UNCERTAIN,
    h_stale.final_decision.value,
    h_stale.arbiter_reason,
)

# 8. Model artifact unavailable or corrupt (graceful fallback)
class MockModelCorrupt:
    def predict(self, fv):
        return ModelPrediction(
            predicted_class="UNCERTAIN",
            predicted_label=None,
            probabilities={},
            confidence=None,
            is_calibrated=False,
            model_version=None,
            inference_latency_ms=0.0,
            status="ERROR",
            error="Corrupt model artifact",
        )

arbiter_fallback = HybridArbiter(
    reliability_engine=ReliabilityEngine(),
    model_manager=MockModelCorrupt(),
)
p_nominal = {
    "node_id": "test-fallback-node",
    "seq": 1,
    "uptime_ms": 2000,
    "sensor_1_c": 25.0,
    "sensor_1_valid": True,
    "sensor_2_c": 25.05,
    "sensor_2_valid": True,
}
h_fallback = arbiter_fallback.evaluate(p_nominal, received_timestamp=base_time)
results["case_8_model_fallback"] = (
    h_fallback.final_decision == Decision.NORMAL,
    h_fallback.final_decision.value,
    h_fallback.arbiter_reason,
)

# Print Summary
print("\n--- SAFETY & FAULT HANDLING TEST MATRIX ---")
all_passed = True
for name, (passed, decision_val, reason) in results.items():
    status_str = "PASS" if passed else "FAIL"
    if not passed:
        all_passed = False
    print(f"[{status_str}] {name}: Decision='{decision_val}' | Reason='{reason}'")

print(f"\nOVERALL SAFETY AUDIT: {'ALL 8 CASES PASSED' if all_passed else 'SOME CASES FAILED'}")
if not all_passed:
    sys.exit(1)
