# DreamACT Project Report

DreamACT implements a compact world-model-assisted action selection loop for
offline robot control. The default experiment uses a CPU-friendly PushT-lite
environment so the full train/evaluate path can run without robot simulators.

The baseline is an ACT-lite behavior cloning policy trained on expert
demonstrations. A separate MLP world model predicts scalar task progress and a
simple risk proxy from the current state and candidate action chunk. At
inference time, Gaussian candidates are generated around the policy action chunk
and reranked with the predicted progress-risk score.

The implementation is designed as a research scaffold: swap in a real dataset,
keep the policy/world-model/reranker contracts, and rerun the same evaluation.

