import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evaluate_temporal_network import Step3ScenarioGenerator, Step3Evaluator

def diagnose():
    gen = Step3ScenarioGenerator(base_seed=20042)
    suite = gen.generate_suite(trials_per_scenario=5, steps_per_trial=30)
    evaluator = Step3Evaluator()

    print("=== GRADUAL DRIFT STEP ANALYSIS ===")
    for trial in suite:
        if trial[0].scenario == 'GRADUAL_SENSOR_DRIFT':
            evaluator.rule_engine.nodes.clear()
            evaluator.temporal_engine.reset_all()
            evaluator.network_monitor.reset_all()
            exp_id = trial[0].experiment_id
            print(f"\n--- Trial: {exp_id} ---")
            for s in trial:
                feat = evaluator.feat_extractor.extract_features(s.payload, received_timestamp=s.received_timestamp)
                r = evaluator.rule_engine.evaluate(s.payload, received_timestamp=s.received_timestamp)
                rf = evaluator.model_manager.predict(feat)
                i_f = evaluator.anomaly_detector.predict(feat)
                t = evaluator.temporal_engine.evaluate(s.payload, received_timestamp=s.received_timestamp)
                n = evaluator.network_monitor.evaluate(s.payload, received_timestamp=s.received_timestamp)
                h = evaluator.hybrid_arbiter._arbitrate(s.payload, r, feat, rf, i_f, t, n)
                
                m1 = t.sensors.get("sensor_1")
                if s.step_index >= 9 and s.step_index <= 16:
                    print(f"Step {s.step_index:02d} (anom={s.is_anomaly}): s1={s.payload['sensor_1_c']:.3f}, s2={s.payload['sensor_2_c']:.3f}, s3={s.payload['sensor_3_c']:.3f} | cusum_pos={m1.cusum_high:.2f}, alarm={m1.cusum_alarm}, healthy={m1.consecutive_healthy_steps} -> {h.final_decision.value} ({h.arbiter_reason[:50]})")

    print("\n=== RECONNECT SCENARIO STEP ANALYSIS ===")
    for trial in suite:
        if trial[0].scenario == 'RECONNECT_AND_DISCONNECT':
            evaluator.rule_engine.nodes.clear()
            evaluator.temporal_engine.reset_all()
            evaluator.network_monitor.reset_all()
            exp_id = trial[0].experiment_id
            print(f"\n--- Trial: {exp_id} ---")
            for s in trial:
                feat = evaluator.feat_extractor.extract_features(s.payload, received_timestamp=s.received_timestamp)
                r = evaluator.rule_engine.evaluate(s.payload, received_timestamp=s.received_timestamp)
                rf = evaluator.model_manager.predict(feat)
                i_f = evaluator.anomaly_detector.predict(feat)
                t = evaluator.temporal_engine.evaluate(s.payload, received_timestamp=s.received_timestamp)
                n = evaluator.network_monitor.evaluate(s.payload, received_timestamp=s.received_timestamp)
                h = evaluator.hybrid_arbiter._arbitrate(s.payload, r, feat, rf, i_f, t, n)
                
                if s.step_index in (11, 12, 13, 17, 18, 19):
                    print(f"Step {s.step_index:02d} (anom={s.is_anomaly}): seq={s.payload['seq']}, uptime={s.payload['uptime_ms']}ms | net_status={n.status if n else None}, is_reconnect={n.is_reconnect if n else None} -> {h.final_decision.value} ({h.arbiter_reason[:50]})")
            break

if __name__ == '__main__':
    diagnose()

