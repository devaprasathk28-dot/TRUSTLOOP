"""Run TRUSTLOOP Step 3 Temporal Intelligence & Network Health Benchmark.

Generates:
- evaluation/baselines/temporal_v1_0_0/temporal_network_report.json
- evaluation/baselines/temporal_v1_0_0/temporal_network_report.md
- evaluation/temporal_network_benchmark_report.json
"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evaluate_temporal_network import Step3Evaluator, Step3ScenarioGenerator

def main():
    print("Generating Step 3 held-out evaluation scenarios (8 scenarios, 5 trials, 30 steps = 1200 samples)...")
    generator = Step3ScenarioGenerator(base_seed=20042)
    suite = generator.generate_suite(trials_per_scenario=5, steps_per_trial=30)

    evaluator = Step3Evaluator()
    print("Executing benchmark across all 4 architectures...")
    report = evaluator.evaluate_suite(suite)

    md_content = evaluator.format_markdown(report)

    output_dir = ROOT / "evaluation" / "baselines" / "temporal_v1_0_0"
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "temporal_network_report.json"
    md_path = output_dir / "temporal_network_report.md"
    top_json = ROOT / "evaluation" / "temporal_network_benchmark_report.json"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    with open(top_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Benchmark complete! Artifacts written to {output_dir}")
    print("\n--- Summary Results ---")
    comp = report["comparative_metrics"]
    for sys_name, m in comp.items():
        print(f"[{sys_name}] Recall: {m['recall_detection_rate']*100:.1f}%, Prec: {m['precision']*100:.1f}%, Pos F1: {m['positive_class_f1']*100:.1f}%, Macro F1: {m['macro_f1']*100:.1f}%, FPR: {m['false_alarm_rate']*100:.1f}%, Latency p50: {m['latency_p50_ms']:.2f}ms")

if __name__ == "__main__":
    main()

