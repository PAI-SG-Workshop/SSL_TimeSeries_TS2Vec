# SSL_TimeSeries_TS2Vec

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 1).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI tracking OXTS signals (15 channels) |
| Verdict | **fail** - no convergence / probe not better than random-init |
| Metric | speed-forecast MSE (m/s)^2 = **9.8344** (reference: chance / trivial baseline = 0.916) |
| Training loss, first 10 % → last 10 % | 1.57519 → 0.131 |
| Compute | 0.012 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 0/4 pass |

![training loss](results/curve.png)

## Status: FAILED the first-pass (S) check

This repository is published on purpose as a **negative result**, so that the attempt, the code and the numbers are
visible. Under the fixed S budget (no tuning) the model did not pass:

- Reason: no convergence / probe not better than random-init.
- speed-forecast MSE (m/s)^2 = **9.8344**, reference (chance / trivial baseline) = 0.916.
- The training loss decreased (1.57519 -> 0.131), so the run converged in the loss sense; the check failed on the evaluation metric.
- Seed repeats 778-781: 0/4 pass.
- Note: the contrastive loss fell clearly, but the speed-forecast probe on the learned features was worse than on a randomly initialised encoder.

This is **not** a claim that the method does not work. Likely causes are the short budget, the very small benchmark,
or a simplification in our implementation (see the docstring of the script in `code/`).

## Feedback wanted

**If you have made this model work, please tell us.** Open an Issue or a Pull Request with what you did:
settings (steps, learning rate, batch size, augmentation, prompt), library versions, the metric you reached, and a
link to your code or log. Fixes to our implementation are very welcome.

이 모델을 성공적으로 학습·실행하신 분은 Issue나 Pull Request로 설정, 버전, 결과를 알려 주세요. 구현 수정 제안도 환영합니다.

## Notes

1491 train / 764 test windows; target = mean forward speed over the next 10 steps; steps 3000

## Method and Workshop deviations

See the docstring at the top of `code/ts2vec.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/ts2vec.py --model ts2vec
python - <<'EOF'
import json; print(json.load(open("runs/ts_ts2vec/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
