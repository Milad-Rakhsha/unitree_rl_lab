# Go2 SCC mixed terrain · Bipedal

The ONNX actor comes from the final checkpoint of `2026-12-29_07-57-36_biped_mixed_schur4x10_seed42`.
This actor trained from scratch for 20,000 PPO updates on rigid and shallow RFT terrain.

Use [policy.onnx](exported/policy.onnx) with its [deployment YAML](params/deploy.yaml).
The 50 Hz actor maps 135 observations to 12 joint actions.

[Reproduce training](../../../../scripts/go2/SCC_MIXED.md) · [Run metadata](params/run.json) · [Environment](params/env.yaml) · [PPO](params/agent.yaml) · [Curriculum history](curriculum.csv)
