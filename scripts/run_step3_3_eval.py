import sys
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from app.evaluate_temporal_network import Step3ScenarioGenerator, Step3Evaluator

def evaluate_step3_3():
    gen = Step3ScenarioGenerator(base_seed=20042)
    suite = gen.generate_suite(trials_per_scenario=5, steps_per_trial=30)
    evaluator = Step3Evaluator()

    all_y_true = []
    all_decisions = []
    all_is_anomaly = []
    sample_records = []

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

            dec = h.final_decision.value
            all_y_true.append(s.is_anomaly)
            all_decisions.append(dec)
            sample_records.append({
                "scenario": sc,
                "step": s.step_index,
                "is_anomaly": s.is_anomaly,
                "is_benign_event": s.is_benign_event,
                "is_transport_event": s.is_transport_event,
                "decision": dec,
                "arbiter_reason": h.arbiter_reason,
            })

    def calc(y_t, y_p, name):
        yt = np.array(y_t, dtype=bool)
        yp = np.array(y_p, dtype=bool)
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
        acc = (tp + tn) / len(yt)

        print(f"=== {name} ===")
        print(f"TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")
        print(f"Precision: {prec*100:.2f}%, Recall: {rec*100:.2f}%, Pos F1: {pos_f1*100:.2f}%, Macro F1: {macro_f1*100:.2f}%, FPR: {fpr*100:.2f}%, FNR: {fnr*100:.2f}%, Acc: {acc*100:.2f}%")
        return {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "pos_f1": round(pos_f1, 4),
            "neg_f1": round(neg_f1, 4),
            "macro_f1": round(macro_f1, 4),
            "fpr": round(fpr, 4),
            "fnr": round(fnr, 4),
            "accuracy": round(acc, 4),
        }

    # Mode 1: Conservative Alert
    y_pred_m1 = [d in ("SENSOR FAULT", "NETWORK FAULT", "UNCERTAIN") for d in all_decisions]
    m1 = calc(all_y_true, y_pred_m1, "Mode 1: Conservative Alert (UNCERTAIN = Alert)")

    # Mode 2: Confirmed Faults Only
    y_pred_m2 = [d in ("SENSOR FAULT", "NETWORK FAULT") for d in all_decisions]
    m2 = calc(all_y_true, y_pred_m2, "Mode 2: Confirmed Faults Only (UNCERTAIN = Abstention)")

    # Per scenario breakdown
    sc_breakdown = {}
    from collections import Counter
    for sc in ["NORMAL_STABLE", "HIGH_AMBIENT_VALID", "GRADUAL_SENSOR_DRIFT", "FROZEN_SENSOR_FLATLINE",
                 "INTERMITTENT_SPIKES", "CORROBORATED_REAL_EVENT", "PACKET_BURST_AND_IRREGULAR", "RECONNECT_AND_DISCONNECT"]:
        sc_recs = [r for r in sample_records if r["scenario"] == sc]
        c = Counter(r["decision"] for r in sc_recs)
        inj_events = sum(1 for r in sc_recs if r["is_anomaly"])
        det_events = sum(1 for r in sc_recs if r["is_anomaly"] and r["decision"] in ("SENSOR FAULT", "NETWORK FAULT", "UNCERTAIN"))
        nom_steps = len(sc_recs) - inj_events
        nom_fps_alert = sum(1 for r in sc_recs if not r["is_anomaly"] and r["decision"] in ("SENSOR FAULT", "NETWORK FAULT", "UNCERTAIN"))
        nom_fps_conf = sum(1 for r in sc_recs if not r["is_anomaly"] and r["decision"] in ("SENSOR FAULT", "NETWORK FAULT"))
        sc_breakdown[sc] = {
            "total_samples": len(sc_recs),
            "injected_events": inj_events,
            "nominal_samples": nom_steps,
            "decisions": dict(c),
            "event_recall": round(det_events / inj_events, 4) if inj_events > 0 else 1.0,
            "alert_fpr": round(nom_fps_alert / nom_steps, 4) if nom_steps > 0 else 0.0,
            "confirmed_fault_fpr": round(nom_fps_conf / nom_steps, 4) if nom_steps > 0 else 0.0,
        }

    print("\nScenario Breakdown:")
    print(json.dumps(sc_breakdown, indent=2))

    return m1, m2, sc_breakdown

if __name__ == '__main__':
    evaluate_step3_3()

