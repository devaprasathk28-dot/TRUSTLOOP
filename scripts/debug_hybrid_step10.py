import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evaluate_temporal_network import Step3ScenarioGenerator, Step3Evaluator

gen = Step3ScenarioGenerator(base_seed=20042)
suite = gen.generate_suite(trials_per_scenario=1, steps_per_trial=30)

evaluator = Step3Evaluator()
for trial in suite:
    if trial[0].scenario == "PACKET_BURST_AND_IRREGULAR":
        evaluator.rule_engine.nodes.clear()
        evaluator.temporal_engine.reset_all()
        evaluator.network_monitor.reset_all()
        for s in trial:
            feat = evaluator.feat_extractor.extract_features(s.payload, received_timestamp=s.received_timestamp)
            r = evaluator.rule_engine.evaluate(s.payload, received_timestamp=s.received_timestamp)
            rf = evaluator.model_manager.predict(feat)
            i_f = evaluator.anomaly_detector.predict(feat)
            t = evaluator.temporal_engine.evaluate(s.payload, received_timestamp=s.received_timestamp)
            n = evaluator.network_monitor.evaluate(s.payload, received_timestamp=s.received_timestamp)
            h = evaluator.hybrid_arbiter._arbitrate(s.payload, r, feat, rf, i_f, t, n)
            if s.is_anomaly or s.step_index in (9, 10, 11, 12, 19, 20, 21):
                print(f"Step {s.step_index:02d}: rule={r.decision.value}, rf={rf.predicted_class}, h_final={h.final_decision.value}, net_status={n.status if n else None}")
                print(f"   h_reason={h.arbiter_reason}")

