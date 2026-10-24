"""TRUSTLOOP Hardware-Free Sensor Telemetry Simulator.

Simulates dual DS18B20 temperature sensors for software-only demonstration
and reliability verification without requiring an ESP32 or Mosquitto broker.

All generated payloads pass directly through the existing pipeline:
Schema Validation -> Reliability Engine Evaluation -> SQLite Persistence -> API.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import threading
import time
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Ensure repository root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.gateway import ingest_payload, initialise_database
from app.reliability import DS18B20_DISCONNECT_C, ReliabilityAssessment

logger = logging.getLogger("trustloop.simulator")


class SimulatorScenario(str, Enum):
    """Supported simulation test scenarios."""

    NORMAL = "normal"
    DRIFT = "drift"
    FLATLINE = "flatline"
    MISSING = "missing"
    DISAGREEMENT = "disagreement"


class SensorSimulator:
    """Thread-safe software sensor simulator for dual DS18B20 telemetry."""

    def __init__(
        self,
        node_id: str = "sim-node-01",
        base_temp_c: float = 24.5,
        default_interval_s: float = 2.0,
    ):
        self.node_id = node_id
        self.base_temp_c = base_temp_c
        self.default_interval_s = default_interval_s

        # Generator state
        self.scenario = SimulatorScenario.NORMAL
        self.seq = 0
        self.uptime_ms = 0
        self.step_count = 0
        self._drift_offset = 0.0
        self._flatline_value = 25.00

        # Concurrency & lifecycle
        self._lock = threading.RLock()
        self._running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._interval_s = default_interval_s

        # Telemetry history for inspection
        self.last_payload: Optional[Dict[str, Any]] = None
        self.last_assessment: Optional[Dict[str, Any]] = None
        self.last_message_id: Optional[int] = None

    def reset(self, initial_seq: int = 0, initial_uptime_ms: int = 0) -> None:
        """Reset sequence, uptime, and scenario state accumulators."""
        with self._lock:
            self.seq = initial_seq
            self.uptime_ms = initial_uptime_ms
            self.step_count = 0
            self._drift_offset = 0.0
            self.last_payload = None
            self.last_assessment = None
            self.last_message_id = None

    def set_scenario(self, scenario: str | SimulatorScenario) -> None:
        """Switch active simulation scenario."""
        if isinstance(scenario, str):
            scenario = SimulatorScenario(scenario.lower())
        with self._lock:
            if self.scenario != scenario:
                self.scenario = scenario
                self.step_count = 0
                self._drift_offset = 0.0

    def generate_sample(
        self,
        scenario: Optional[str | SimulatorScenario] = None,
    ) -> Dict[str, Any]:
        """Generate a single telemetry payload according to existing schema.

        Fields match exact gateway schema requirements:
        - node_id: str (clearly marked as simulated)
        - seq: non-negative int
        - uptime_ms: non-negative int
        - sensor_1_c: float | None
        - sensor_1_valid: bool
        - sensor_2_c: float | None
        - sensor_2_valid: bool
        - is_simulated: True (backward-compatible marker)
        """
        active_scenario = (
            SimulatorScenario(scenario.lower())
            if isinstance(scenario, str)
            else (scenario or self.scenario)
        )

        with self._lock:
            self.step_count += 1
            step_idx = self.step_count

            # Advance sequence and uptime by interval
            step_uptime_delta = max(100, int(self._interval_s * 1000))
            self.uptime_ms += step_uptime_delta

            s1_c: Optional[float] = None
            s2_c: Optional[float] = None
            s1_valid = True
            s2_valid = True

            # ---------------------------------------------------------
            # 1. Normal: realistic small variation, close agreement
            # ---------------------------------------------------------
            if active_scenario == SimulatorScenario.NORMAL:
                self.seq += 1
                noise_1 = round(random.uniform(-0.15, 0.15), 2)
                noise_2 = round(random.uniform(-0.15, 0.15), 2)
                s1_c = round(self.base_temp_c + noise_1, 2)
                s2_c = round(self.base_temp_c + 0.1 + noise_2, 2)

            # ---------------------------------------------------------
            # 2. Drift: gradual deviation of sensor 1 from stable sensor 2
            # ---------------------------------------------------------
            elif active_scenario == SimulatorScenario.DRIFT:
                self.seq += 1
                ref_noise = round(random.uniform(-0.10, 0.10), 2)
                s2_c = round(self.base_temp_c + ref_noise, 2)

                # Each step gradually increases deviation by 0.40 C
                s1_c = round(self.base_temp_c + self._drift_offset + round(random.uniform(-0.05, 0.05), 2), 2)
                self._drift_offset += 0.40

            # ---------------------------------------------------------
            # 3. Flatline: sensor 1 frozen; sensor 2 varies naturally
            # ---------------------------------------------------------
            elif active_scenario == SimulatorScenario.FLATLINE:
                self.seq += 1
                s1_c = float(self._flatline_value)  # Identical constant reading
                s2_var = 0.45 * math.sin(step_idx * 0.7) + random.uniform(-0.15, 0.15)
                s2_c = round(self.base_temp_c + s2_var, 2)

            # ---------------------------------------------------------
            # 4. Missing Data: sequence skips or intermittent sensor drop
            # ---------------------------------------------------------
            elif active_scenario == SimulatorScenario.MISSING:
                if step_idx % 3 == 0:
                    # Packet drop: sequence number jumps ahead by 3
                    self.seq += 3
                    s1_c = round(self.base_temp_c + round(random.uniform(-0.1, 0.1), 2), 2)
                    s2_c = round(self.base_temp_c + 0.1 + round(random.uniform(-0.1, 0.1), 2), 2)
                elif step_idx % 5 == 0:
                    # Sensor 1 disconnect fault reading
                    self.seq += 1
                    s1_c = DS18B20_DISCONNECT_C
                    s1_valid = False
                    s2_c = round(self.base_temp_c + round(random.uniform(-0.1, 0.1), 2), 2)
                else:
                    self.seq += 1
                    s1_c = round(self.base_temp_c + round(random.uniform(-0.1, 0.1), 2), 2)
                    s2_c = round(self.base_temp_c + 0.1 + round(random.uniform(-0.1, 0.1), 2), 2)

            # ---------------------------------------------------------
            # 5. Disagreement: sensors diverge beyond 2.0 C threshold
            # ---------------------------------------------------------
            elif active_scenario == SimulatorScenario.DISAGREEMENT:
                self.seq += 1
                s1_c = round(self.base_temp_c + round(random.uniform(-0.1, 0.1), 2), 2)
                # Diverge by 5.5 C (well over 2.0 C limit)
                s2_c = round(self.base_temp_c + 5.5 + round(random.uniform(-0.1, 0.1), 2), 2)

            else:
                self.seq += 1
                s1_c = self.base_temp_c
                s2_c = self.base_temp_c

            payload = {
                "node_id": self.node_id,
                "seq": self.seq,
                "uptime_ms": self.uptime_ms,
                "sensor_1_c": s1_c,
                "sensor_1_valid": s1_valid,
                "sensor_2_c": s2_c,
                "sensor_2_valid": s2_valid,
                "is_simulated": True,
                "scenario": active_scenario.value,
            }
            return payload

    def step(
        self,
        scenario: Optional[str | SimulatorScenario] = None,
        received_timestamp: Optional[float] = None,
    ) -> Tuple[int, ReliabilityAssessment]:
        """Execute one simulation step through the existing pipeline.

        Directly invokes gateway.ingest_payload, evaluating reliability
        and writing to sensor_messages & reliability_assessments tables.
        """
        payload = self.generate_sample(scenario)
        topic = f"trustloop/{self.node_id}/raw"
        message_id, assessment = ingest_payload(
            payload, topic=topic, received_timestamp=received_timestamp
        )

        with self._lock:
            self.last_payload = payload
            self.last_message_id = message_id
            self.last_assessment = assessment.to_dict()

        return message_id, assessment

    def start(
        self,
        scenario: str | SimulatorScenario = SimulatorScenario.NORMAL,
        interval_s: float = 2.0,
        count: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Start the background simulation loop safely without duplicate threads."""
        if isinstance(scenario, str):
            scenario = SimulatorScenario(scenario.lower())

        with self._lock:
            if self._running:
                # Update parameters on active runner without spawning duplicate threads
                self.scenario = scenario
                self._interval_s = max(0.1, interval_s)
                return self.get_status()

            self.scenario = scenario
            self._interval_s = max(0.1, interval_s)
            self._running = True
            self._stop_event.clear()

        def _worker():
            initialise_database()
            generated = 0
            while not self._stop_event.is_set():
                try:
                    self.step()
                    generated += 1
                    if count is not None and generated >= count:
                        break
                except Exception as exc:
                    logger.error("Simulation step error: %s", exc)

                self._stop_event.wait(self._interval_s)

            with self._lock:
                self._running = False

        self._thread = threading.Thread(
            target=_worker,
            name="trustloop-sensor-simulator",
            daemon=True,
        )
        self._thread.start()
        return self.get_status()

    def stop(self) -> Dict[str, Any]:
        """Stop background simulation loop."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        with self._lock:
            self._running = False
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        """Return current simulator configuration and operational status."""
        with self._lock:
            return {
                "running": self._running,
                "scenario": self.scenario.value,
                "node_id": self.node_id,
                "interval_s": self._interval_s,
                "step_count": self.step_count,
                "seq": self.seq,
                "uptime_ms": self.uptime_ms,
                "last_message_id": self.last_message_id,
                "last_payload": self.last_payload,
                "last_assessment": self.last_assessment,
            }


# Singleton simulator instance for control from API / CLI
simulator = SensorSimulator(node_id="sim-node-01")


def run_cli():
    """Command-line interface for the TRUSTLOOP sensor simulator."""
    parser = argparse.ArgumentParser(
        description="TRUSTLOOP Sensor Simulator (Software-only, No ESP32/Mosquitto Required)"
    )
    parser.add_argument(
        "--scenario",
        choices=["normal", "drift", "flatline", "missing", "disagreement"],
        default="normal",
        help="Simulation scenario (default: normal)",
    )
    parser.add_argument(
        "--step",
        action="store_true",
        help="Generate a single step and exit",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Generate N samples then stop",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Interval between samples in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--node-id",
        type=str,
        default="sim-node-01",
        help="Node ID for simulated telemetry (default: sim-node-01)",
    )

    args = parser.parse_args()

    sim = SensorSimulator(
        node_id=args.node_id,
        default_interval_s=args.interval,
    )
    initialise_database()

    print(f"=== TRUSTLOOP Sensor Simulator ===")
    print(f"Node ID:  {args.node_id}")
    mode_str = "Single step" if args.step else f"Stream (count={args.count if args.count is not None else 'infinite'})"
    print(f"Mode:     {mode_str}")
    print(f"Pipeline: app.gateway.ingest_payload -> SQLite -> ReliabilityEngine")
    print("-" * 50)

    if args.step:
        msg_id, assessment = sim.step(args.scenario)
        payload = sim.last_payload
        print(f"Message #{msg_id}:")
        print(f"  Payload:    {json.dumps(payload)}")
        print(f"  Decision:   {assessment.decision.value}")
        print(f"  Score:      {assessment.reliability_score:.1f}/100")
        print(f"  Reason:     {assessment.primary_reason}")
        return

    # Continuous or count-limited stream
    sim.start(scenario=args.scenario, interval_s=args.interval, count=args.count)
    try:
        while sim._running:
            status = sim.get_status()
            if status.get("last_payload"):
                payload = status["last_payload"]
                assessment = status.get("last_assessment") or {}
                print(
                    f"[{time.strftime('%H:%M:%S')}] #{status['last_message_id']} "
                    f"S1={payload.get('sensor_1_c')}C S2={payload.get('sensor_2_c')}C "
                    f"Decision={assessment.get('decision')} Score={assessment.get('reliability_score')} | "
                    f"{assessment.get('primary_reason')}"
                )
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopping simulator...")
        sim.stop()
        print("Simulation stopped.")


if __name__ == "__main__":
    run_cli()
