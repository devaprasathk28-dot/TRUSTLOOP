"""Detailed diagnosis script for Step 3.2.
Investigates:
1. Intermittent spike decisions and recovery mechanism
2. High ambient residual 8 UNCERTAIN decisions
3. Confusion matrices under Confirmed Fault vs Alert interpretations
4. Historical baseline comparison (Step 3 vs Step 3.1)
"""

from collections import Counter, defaultdict
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evaluate_temporal_network import Step3Evaluator, Step3ScenarioGenerator
from app.hybrid import Decision

def diagnose_all():
    gen = Step3ScenarioGenerator(base_seed=20042)
    suite = gen.generate_suite(trials_per_scenario=5, steps_per_trial=30)
    evaluator = Step3Evaluator()

    # Store all sample details
    sample_details = []

    for trial in suite:
        sc = trial[0].scenario
        exp_id = trial[0].experiment_id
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

            sample_details.append({
                "scenario": sc,
                "trial": exp_id,
                "step": s.step_index,
                "is_anomaly": s.is_anomaly,
                "is_benign_event": s.is_benign_event,
                "is_transport_event": s.is_transport_event,
                "payload": s.payload,
                "decision": h.final_decision.value,
                "arbiter_reason": h.arbiter_reason,
                "rule_decision": r.decision.value,
                "rule_reasons": r.reasons,
                "rf_class": rf.predicted_class,
                "if_anomaly": i_f.is_anomaly,
                "temporal_reasons": t.reasons if t else [],
                "temporal_spike_active": t.intermittent_spikes_detected if t else False,
                "cusum_drift": t.drift_detected if t else False,
                "network_status": n.status if n else "NONE",
                "network_reasons": n.reasons if n else [],
            })

    # 1. Investigate INTERMITTENT_SPIKES
    print("=" * 80)
    print("1. INTERMITTENT_SPIKES INVESTIGATION")
    print("=" * 80)
    spike_samples = [s for s in sample_details if s["scenario"] == "INTERMITTENT_SPIKES"]
    print(f"Total INTERMITTENT_SPIKES samples: {len(spike_samples)}")
    spike_decisions = Counter(s["decision"] for s in spike_samples)
    print(f"Decisions breakdown: {dict(spike_decisions)}")

    # Look at decision by step index across the 5 trials
    by_step = defaultdict(Counter)
    for s in spike_samples:
        by_step[s["step"]][s["decision"]] += 1

    print("\nDecisions by step index across 5 trials:")
    for step in range(30):
        counts = dict(by_step[step])
        is_inj = (step >= 10 and step % 5 == 0)
        print(f"  Step {step:02d} (Injected={is_inj}): {counts}")

    print("\nSample reasons for UNCERTAIN in INTERMITTENT_SPIKES:")
    uncertain_spike_samples = [s for s in spike_samples if s["decision"] == "UNCERTAIN"]
    reason_counts = Counter(s["arbiter_reason"] for s in uncertain_spike_samples)
    for r, count in reason_counts.most_common(5):
        print(f"  [{count} times] {r}")

    # 2. Investigate HIGH_AMBIENT_VALID
    print("\n" + "=" * 80)
    print("2. HIGH_AMBIENT_VALID RESIDUAL 8 UNCERTAIN INVESTIGATION")
    print("=" * 80)
    high_amb_samples = [s for s in sample_details if s["scenario"] == "HIGH_AMBIENT_VALID"]
    high_amb_decisions = Counter(s["decision"] for s in high_amb_samples)
    print(f"Decisions breakdown: {dict(high_amb_decisions)}")

    uncertain_amb = [s for s in high_amb_samples if s["decision"] == "UNCERTAIN"]
    print(f"Uncertain count: {len(uncertain_amb)}")
    for s in uncertain_amb:
        print(f"  Trial={s['trial']}, Step={s['step']}, Decision={s['decision']}")
        print(f"    Payload: s1={s['payload']['sensor_1_c']}, s2={s['payload']['sensor_2_c']}, s3={s['payload']['sensor_3_c']}")
        print(f"    Arbiter reason: {s['arbiter_reason']}")
        print(f"    RF class: {s['rf_class']}, IF anom: {s['if_anomaly']}")
        print(f"    Rule decision: {s['rule_decision']}, Rule reasons: {s['rule_reasons']}")
        print(f"    Temporal reasons: {s['temporal_reasons']}")

    # 3. Two-Tier Confusion Matrix & Recalculation
    print("\n" + "=" * 80)
    print("3. INDEPENDENT METRIC RECALCULATION & SEPARATION")
    print("=" * 80)
    
    # Let's count the 5 discrete decisions across all 1200 samples
    total_decisions = Counter(s["decision"] for s in sample_details)
    print(f"Total 5-decision distribution (1200 samples): {dict(total_decisions)}")

    by_scenario_decisions = defaultdict(Counter)
    for s in sample_details:
        by_scenario_decisions[s["scenario"]][s["decision"]] += 1

    print("\nPer-scenario decision distribution:")
    for sc, counts in by_scenario_decisions.items():
        print(f"  {sc:30s}: {dict(counts)}")

    # Definition A: Confirmed Faults/Events Only
    # Anomaly flag = Decision in (SENSOR_FAULT, NETWORK_FAULT, REAL_EVENT)
    # (or if looking strictly at fault detection vs nominal, let's see)
    def calc_metrics(y_true, y_pred, name=""):
        import numpy as np
        yt = np.array(y_true, dtype=bool)
        yp = np.array(y_pred, dtype=bool)
        tp = int(np.sum(yt & yp))
        fp = int(np.sum(~yt & yp))
        fn = int(np.sum(yt & ~yp))
        tn = int(np.sum(~yt & ~yp))
        
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        pos_f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        
        neg_prec = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        neg_rec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        neg_f1 = (2 * neg_prec * neg_rec) / (neg_prec + neg_rec) if (neg_prec + neg_rec) > 0 else 0.0
        macro_f1 = (pos_f1 + neg_f1) / 2.0
        
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
        acc = (tp + tn) / len(yt) if len(yt) > 0 else 0.0

        print(f"--- Metric Mode: {name} ---")
        print(f"  TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")
        print(f"  Precision: {prec:.4f} ({prec*100:.2f}%)")
        print(f"  Recall:    {rec:.4f} ({rec*100:.2f}%)")
        print(f"  Pos F1:    {pos_f1:.4f} ({pos_f1*100:.2f}%)")
        print(f"  Neg F1:    {neg_f1:.4f} ({neg_f1*100:.2f}%)")
        print(f"  Macro F1:  {macro_f1:.4f} ({macro_f1*100:.2f}%)")
        print(f"  FPR:       {fpr:.4f} ({fpr*100:.2f}%)")
        print(f"  FNR:       {fnr:.4f} ({fnr*100:.2f}%)")
        print(f"  Accuracy:  {acc:.4f} ({acc*100:.2f}%)")
        return {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "recall": rec, "pos_f1": pos_f1,
            "neg_f1": neg_f1, "macro_f1": macro_f1, "fpr": fpr, "fnr": fnr, "acc": acc
        }

    # Mode 1: Step 3.1 Reported Alert Metric (Treats UNCERTAIN as alert/positive)
    y_true_all = [s["is_anomaly"] for s in sample_details]
    y_pred_alert = [s["decision"] in ("SENSOR FAULT", "NETWORK FAULT", "UNCERTAIN") for s in sample_details]
    m_alert = calc_metrics(y_true_all, y_pred_alert, name="Mode 1: Conservative Alert (UNCERTAIN = Alert)")

    # Mode 2: Confirmed Faults Only (UNCERTAIN is abstention / not confirmed fault)
    y_pred_confirmed = [s["decision"] in ("SENSOR FAULT", "NETWORK FAULT") for s in sample_details]
    m_conf = calc_metrics(y_true_all, y_pred_confirmed, name="Mode 2: Confirmed Faults Only (UNCERTAIN = Abstention)")

    # Mode 3: Confirmed Faults & Real Events
    y_pred_conf_event = [s["decision"] in ("SENSOR FAULT", "NETWORK FAULT", "REAL EVENT") for s in sample_details]
    m_conf_ev = calc_metrics(y_true_all, y_pred_conf_event, name="Mode 3: Confirmed Faults & Real Events")

    # 4. Database Reconciliation
    print("\n" + "=" * 80)
    print("4. DATABASE RECORD COUNT RECONCILIATION")
    print("=" * 80)
    db_path = ROOT / "data" / "trustloop.db"
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        
        # Total in sensor_messages
        cur.execute("SELECT count(*) FROM sensor_messages")
        total_sensor_msgs = cur.fetchone()[0]
        print(f"Total rows in sensor_messages: {total_sensor_msgs}")

        # SQL_PHYSICAL_WHERE
        cur.execute("SELECT count(*) FROM sensor_messages WHERE node_id NOT LIKE '%sim%' AND node_id NOT LIKE '%demo%' AND node_id NOT LIKE '%eval%'")
        phys_msgs = cur.fetchone()[0]
        print(f"Rows matching SQL_PHYSICAL_WHERE: {phys_msgs}")

        # Let's check node_id breakdown
        cur.execute("SELECT node_id, count(*) FROM sensor_messages GROUP BY node_id")
        nodes = cur.fetchall()
        print(f"Node ID counts: {nodes}")

        # Check assessments table
        try:
            cur.execute("SELECT count(*) FROM assessments")
            total_assess = cur.fetchone()[0]
            print(f"Total rows in assessments: {total_assess}")
        except Exception as e:
            print(f"Assessments table query error: {e}")

        conn.close()

    # Check for any backup DBs in data/
    data_dir = ROOT / "data"
    for p in data_dir.glob("*.db*"):
        print(f"Found DB file: {p.name} ({p.stat().st_size} bytes)")
        if "bak" in p.name:
            try:
                c = sqlite3.connect(str(p))
                cu = c.cursor()
                cu.execute("SELECT count(*) FROM sensor_messages")
                print(f"  -> Total sensor_messages in {p.name}: {cu.fetchone()[0]}")
                c.close()
            except Exception as e:
                print(f"  -> Could not query {p.name}: {e}")

if __name__ == "__main__":
    diagnose_all()
