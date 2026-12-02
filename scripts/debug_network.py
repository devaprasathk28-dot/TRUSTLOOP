import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evaluate_temporal_network import Step3ScenarioGenerator
from app.network_health import NetworkHealthMonitor

gen = Step3ScenarioGenerator(base_seed=20042)
suite = gen.generate_suite(trials_per_scenario=1, steps_per_trial=30)

monitor = NetworkHealthMonitor()
for trial in suite:
    if trial[0].scenario == "PACKET_BURST_AND_IRREGULAR":
        monitor.reset_all()
        for s in trial:
            assess = monitor.evaluate(s.payload, received_timestamp=s.received_timestamp)
            if s.is_anomaly or s.step_index in (9, 10, 11, 12, 19, 20, 21):
                print(f"Step {s.step_index:02d} (anom={s.is_anomaly}): seq={s.payload.get('seq')}, gap={assess.sequence_gap}, burst={assess.is_burst_loss}, dup={assess.is_duplicate}, status={assess.status}, reasons={assess.reasons}")

