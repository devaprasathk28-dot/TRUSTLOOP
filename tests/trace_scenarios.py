"""Diagnostic trace utility for TRUSTLOOP simulation scenarios.

This utility runs bounded scenario sequences through the simulator pipeline
and prints the resulting decisions, scores, and explainable diagnostic reasons.
By default, it operates on an isolated temporary database to prevent mutating
the development SQLite database. Pass --persist to record into data/trustloop.db.
"""

import argparse
import gc
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

# Ensure repository root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_diagnostic_trace(persist: bool = False, steps_per_scenario: int = 12):
    from app.gateway import initialise_database, reliability_engine
    from app.simulate import simulator

    scenarios = ["normal", "drift", "flatline", "missing", "disagreement"]

    temp_dir = None
    db_patch = None
    if not persist:
        temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        temp_db = Path(temp_dir.name) / "trace_trustloop.db"
        db_patch = patch("app.gateway.DB_PATH", temp_db)
        db_patch.start()
        initialise_database()
        print(f"[TRUSTLOOP] Operating on isolated diagnostic database: {temp_db}")
    else:
        print("[TRUSTLOOP] WARNING: Operating directly on persistent database data/trustloop.db")

    try:
        for sc in scenarios:
            simulator.reset()
            reliability_engine.nodes.clear()
            print(f"\n==================== SCENARIO: {sc.upper()} ====================")
            base_time = 1000000.0
            for i in range(1, steps_per_scenario + 1):
                sim_time = base_time + (i * 2.0)
                msg_id, assess = simulator.step(scenario=sc, received_timestamp=sim_time)
                p = simulator.last_payload or {}
                s1 = p.get("sensor_1_c")
                s2 = p.get("sensor_2_c")
                seq = p.get("seq")
                s1_val = p.get("sensor_1_valid")
                s2_val = p.get("sensor_2_valid")
                dec = assess.decision.value
                score = assess.reliability_score
                reason = assess.primary_reason

                s1_str = f"{s1:6.1f}°C" if isinstance(s1, (int, float)) else "  None "
                s2_str = f"{s2:6.1f}°C" if isinstance(s2, (int, float)) else "  None "
                seq_str = f"{seq:2d}" if isinstance(seq, int) else " N/A"

                print(
                    f"Step {i:2d}: Seq={seq_str} | "
                    f"S1={s1_str} ({'OK' if s1_val else 'ERR'}) | "
                    f"S2={s2_str} ({'OK' if s2_val else 'ERR'}) | "
                    f"Score={score:5.1f} | Decision={dec:12s} | Reason: {reason}"
                )
    finally:
        if db_patch:
            db_patch.stop()
        if temp_dir:
            gc.collect()
            temp_dir.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TRUSTLOOP Scenario Trace Utility")
    parser.add_argument(
        "--persist",
        action="store_true",
        help="Write trace records to data/trustloop.db instead of an isolated temporary database",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=12,
        help="Number of steps per scenario to execute (default: 12)",
    )
    args = parser.parse_args()
    run_diagnostic_trace(persist=args.persist, steps_per_scenario=args.steps)
