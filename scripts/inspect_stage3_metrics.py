import json

def main():
    with open('models/stage3_downstream_v1_0_0/stage3_evaluation_results.json') as f:
        r = json.load(f)

    classes = ['NORMAL', 'REAL_EVENT', 'SENSOR_FAULT', 'NETWORK_FAULT', 'UNCERTAIN']
    for rep, p in r['overall_test'].items():
        print('=' * 60)
        print(f"REPRESENTATION: {rep}")
        print('=' * 60)
        for c in classes:
            meta = p['per_class'][c]
            print(f"  {c:<15}: Precision={meta['precision']:.3f}, Recall={meta['recall']:.3f}, Support={meta['support']}")
        print(f"  FPR: {p['false_positive_rate']*100:.2f}% | FNR: {p['false_negative_rate']*100:.2f}%")
        print(f"  Missed Sensor Faults: {p['missed_sensor_fault_rate']*100:.2f}%")
        print(f"  Missed Network Faults: {p['missed_network_fault_rate']*100:.2f}%")
        print(f"  False Real Event Rate: {p['false_real_event_rate']*100:.2f}%")
        print(f"  3-Sensor Macro F1: {r['three_sensor_test'][rep]['macro_f1']:.4f}")
        print(f"  2-Sensor Macro F1: {r['two_sensor_test'][rep]['macro_f1']:.4f}")

if __name__ == '__main__':
    main()

