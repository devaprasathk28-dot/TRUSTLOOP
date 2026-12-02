import hashlib
import json
import pathlib

def main():
    with open('evaluation/stage2_5_pre_hashes.json') as f:
        pre = json.load(f)

    post = {}
    all_match = True
    print("FROZEN ARTIFACT VERIFICATION:")
    for path_str, meta in pre.items():
        p = pathlib.Path(path_str)
        cur_hash = hashlib.sha256(p.read_bytes()).hexdigest()
        cur_size = p.stat().st_size
        post[path_str] = {'sha256': cur_hash, 'size_bytes': cur_size}
        if cur_hash != meta['sha256']:
            print(f"  [MISMATCH] {path_str}")
            all_match = False
        else:
            print(f"  [OK] {path_str}: {cur_hash[:16]}... (size: {cur_size} bytes)")

    # Record new derivative model
    p_deriv = pathlib.Path('models/ssl_tcn_d8_derivative_v1_0_0/best_checkpoint.pt')
    d_hash = hashlib.sha256(p_deriv.read_bytes()).hexdigest()
    d_size = p_deriv.stat().st_size
    post['models/ssl_tcn_d8_derivative_v1_0_0/best_checkpoint.pt'] = {
        'sha256': d_hash,
        'size_bytes': d_size
    }
    print(f"\nNEW STRATEGY B MODEL ARTIFACT:")
    print(f"  [CREATED] models/ssl_tcn_d8_derivative_v1_0_0/best_checkpoint.pt")
    print(f"            SHA-256: {d_hash}")
    print(f"            Size: {d_size} bytes")

    with open('evaluation/stage2_5_post_hashes.json', 'w') as f:
        json.dump(post, f, indent=2)

    print(f"\nALL 9 FROZEN REFERENCE ARTIFACTS VERIFIED: {'PASS' if all_match else 'FAIL'}")

if __name__ == '__main__':
    main()

