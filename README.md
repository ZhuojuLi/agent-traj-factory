# Agent Trajectory Factory

[![CI](https://github.com/ZhuojuLi/agent-traj-factory/actions/workflows/ci.yml/badge.svg)](https://github.com/ZhuojuLi/agent-traj-factory/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Modular trajectory refinement toolkit for long-horizon multi-turn Agent post-training (SFT / RLVR).

```mermaid
flowchart LR
  A["Raw JSONL"] --> B["1. Error Mining"] --> C["2. Receipt & Judge"] --> D["3. Atomic Window"] --> E["4. 0%-Leak Split"] --> F["5. Gated NLL + Sidecar"]
```

## Quickstart

```bash
pip install -e ".[torch,dev]" && CUDA_VISIBLE_DEVICES="" pytest --cov=trajfactory -q
python examples/gen_synthetic.py --output /tmp/traj_demo/raw_200.jsonl --count 200 --seed 42
trajfactory pipeline --input /tmp/traj_demo/raw_200.jsonl --out-dir /tmp/traj_demo/out --config config.example.yaml --nll-source placeholder
```

## What

`agent-traj-factory` (`trajfactory`) refines multi-turn tool-use trajectories into strict 3-field ChatML shards (`{"uuid", "messages", "tools"}`) with orthogonal token-weight sidecars via error mining, receipt verification, hard-budget atomic windowing, 0%-leak splitting, and correctness-gated NLL weighting.

## Why

Long-horizon rollouts mix valid recovery with failed tool calls, false-green claims, sandbox probes, and context overflow. Uniform SFT reinforces hallucinated completions and broken tool pairs, while naive high-NLL upweighting amplifies error noise. `agent-traj-factory` locks faulty blocks strictly to `0.0` weight while enforcing `total_tokens <= window_tokens` and conserving 100% of supervised tokens across windows.

## Architecture

| Stage | Module | Core Guarantee |
|---|---|---|
| Schema | `trajfactory.schema` | `Trajectory` / `Turn` / `ToolCall` / `ToolReceipt` validation + 3-field `uuid/messages/tools` export |
| Mining | `trajfactory.mine` | Streaming YAML regex + structural scanner across 7 error/probe classes (separates read noise) |
| Judge | `trajfactory.judge` | 100% false-green receipt verifier, heuristics (stalled edits, runaway reasoning, abandonment, `t` & `t+1` probe contagion), and AB/BA `MockJudge` / `OpenAIHTTPJudge` |
| Window | `trajfactory.window.atomic_window` | Hard `total_tokens <= window_tokens` cap; 0 split tool pairs; priority `loss_mask=0` prefix (pinned -> dep reads -> recent `K` -> folded history) |
| Split | `trajfactory.window.dedup_split` | Strips `<environment_context>` / `<system-reminder>`, resolves `instruction.md` reads, and splits connected components with 0% Train/Val overlap |
| Weight & CE | `trajfactory.weight`, `trajfactory.train` | 6-region partitioner, OLS calibration (`NLL ~ log(tokens) + log(steps) + is_split`), `0.0`-locked gating, sidecar audit, and NaN-safe `weighted_cross_entropy` |

## Verified Results

Reproduced offline on CPU (`CUDA_VISIBLE_DEVICES=""`) via `pytest` and the 200-trajectory CLI run (`--seed 42`, `window_tokens=4096`):

- **Tests & Coverage**: **78 passed** (unit + Hypothesis property tests), **96.57% line coverage**, `ruff check .` 0 errors.
- **Error Mining**: 200 trajectories -> **120** with hits (**405** active error/probe hits across 7 classes, **0** read-noise misclassifications).
- **Receipt & Contagion Gates**: **25 / 25 (100.0%)** false-green claims intercepted; **15 / 15 (100.0%)** two-turn socket-probe contagion cases flagged (`turn t` & `t+1`); **135 / 200** pass process judge.
- **Atomic Windowing & 96-tx Stress**: 200 trajectories -> **230** windows (**15** long rollouts split, max **3,950 <= 4,096** tokens, **0** broken tool pairs, **57,020 / 57,020 (100.0%)** supervised tokens conserved, **45** receipts folded, **15** dep reads preserved, **45** overflow prefix txs evicted); 96-tx SWE stress rollout (`25,377` tokens) -> **13** windows with **max `4,094 <= 4,096`** tokens (**0** overflows, **5,040 / 5,040** supervised tokens conserved).
- **0%-Leak Split**: 230 windows -> **185** connected components -> **203** train (164 unique tasks) and **27** val (21 unique tasks), **0.0% Train/Val task-hash overlap**.
- **Gated NLL & Sidecar**: Train (**6,656** blocks, **20,916** clean supervised tokens, drift `4.00e-11 < 1e-6`) and Val (**1,059** blocks, **3,104** clean supervised tokens, drift `6.37e-12 < 1e-6`) pass UUID & SHA-256 reconciliation (`ok: true`).

## Limitations

- The offline CPU quickstart / synthetic demo computes token NLLs via a deterministic hash-based placeholder (`--nll-source placeholder`) for zero-GPU reproducibility, whereas production refinement ingests actual reference/teacher model forward-pass token NLLs (`--nll-source precomputed` via `Turn.token_nlls`) and subword alignment into `weight/block_nll.py` & `weight/sidecar.py`.
- `config.example.yaml` values are illustrative defaults, not tuned production hyperparameters.
- Open-ended judging requires pointing `OpenAIHTTPJudge` to a live endpoint instead of `MockJudge`.

## License

[MIT License](LICENSE) · Copyright (c) 2026 Zhuoju Li.
