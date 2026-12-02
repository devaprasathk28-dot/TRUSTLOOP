import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from collections import Counter, defaultdict
import numpy as np

from app.evaluate_temporal_network import Step3Evaluator, Step3ScenarioGenerator
from app.hybrid import Decision
from app.network_health import NetworkHealthMonitor, NodeNetworkTracker
from app.temporal import TemporalIntelligenceEngine, SensorTemporalTracker

def run_simulation():
    gen = Step3ScenarioGenerator(base_seed=20042)
    suite = gen.generate_suite(trials_per_scenario=5, steps_per_trial=30)
    
    # We will test calibration directly in the evaluator
    evaluator = Step3Evaluator()
    
    # Let's inspect PACKET_BURST_AND_IRREGULAR and INTERMITTENT_SPIKES
    print("Testing current baseline...")
    # Trace per scenario
    scenario_decisions = defaultdict(Counter)
    
    for trial in suite:
        sc = trial[0].scenario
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
            
            scenario_decisions[sc][h.final_decision.value] += 1
            
    print("Current baseline per-scenario decisions:")
    for sc, c in scenario_decisions.items():
        print(f"  {sc:30s}: {dict(c)}")

if __name__ == '__main__':
    run_simulation()
