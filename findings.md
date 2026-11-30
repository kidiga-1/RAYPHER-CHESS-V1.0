# RAYPHER-CHESS-V1.0 — Engineering & Experimental Findings

**Hardware:** Apple MacBook Air M5 (`16GB` Unified Memory, PyTorch `mps`, `bfloat16` compute + `fp32` reductions/norms/loss)  
**Benchmark Reference:** Google DeepMind Searchless Chess (`arXiv:2402.04494`) — `9M` @ `~2,007` Elo (`~530M` positions)

---

## 1. Architecture & Pipeline Verification

- **Tokenization & Canonical Embedder (`Plan-V3.md`):**
  - Built 13-token Rust `WordLevel` tokenizer (`chess_board_tokenizer.json`, Transformers v5 `PreTrainedTokenizerFast` wrapper).
  - Polars `str.replace_many` + `np.frombuffer` vocab LUT achieved **`1,567,304 FENs/s`** (`0.064s` for `100k` FENs), passing Gate 1 (`10,000 × 64`, `max_id <= 12`) and Gate 3 (`< 0.5s`).
  - `ChessNativeEmbedderV3` (`19`-channel square features, static LUT canonicalization `^ 56`) passed Gate 2 (**`0.0e+00`** bitwise color-flip diff) and Gate 4 (`encode_board=0.185ms`, `encode_moves=0.534ms` at `B=64, K=35`, `0` NaNs).
- **Model (`RaypherChessV1`, `4M` tier = `6.96M` total / `~4M` active params):**
  - Passed all 4 pre-training gates: Canonical Symmetry (`0.00e+00`), Prefix-Cache Equivalence (`1.55e-06` vs. full `[B*K, 67, D]`), Zero-Loop AST Audit (`0` `For`/`While` nodes in hot paths), and MPS `bfloat16` Memory/Throughput (`4M` `0.17 GB`, `25M` `0.44 GB`).

---

## 2. Systems & MPS Optimization Findings

1. **`non_blocking=True` Memory Corruption Bug:**
   - Using `.to(device, non_blocking=True)` on temporary NumPy slices (`torch.from_numpy(np.array(...))`) allowed Python to garbage-collect the temporary array before MPS's async copy completed, causing `torch.AcceleratorError: index 64/65 is out of bounds`.
   - **Fix:** Synchronous `.to(device)` in `train.py` (`2.5 ms/step`, `0.3%` of step time at `B=128`).
2. **Shape-Batched `ScionHybridV3` & Batch Size Scaling:**
   - Stacking same-shaped hidden matrices (`40` tensors → `7` shape groups) + fused `AdamW` + `foreach` `expert_bias` update cut optimizer time from **`163.4 ms → 30.7 ms/step`** at `B=32`.
   - Raising batch size `B=32 → 128` reduced per-sample cost from `9.83 ms → 6.68 ms/sample` (`~1 hr/epoch` on `500k` FENs), with **`650–777 MB`** Python RSS, **`0.00 MB`** swap, and **zero** thermal throttling.
   - `ScionHybridV3` updates `66.3%` of parameters (`4.61M`, Newton-Schulz) and `AdamW(weight_decay=0.0)` updates `33.7%` (`2.34M`, embeddings/norms/gates/router/Smolgen/heads).

---

## 3. Training Runs & `0-Ply` Stockfish Benchmarks (`4M` Tier)

All positions were extracted from `25,000` unfiltered Lichess games (`1,446,398` canonically deduplicated FENs: `1,301,758` train / `144,640` test).

| Run | Data & Labeling | Epochs / Batch | `val_loss` | `val_win_mae` | `green_top1` | Green Legality | vs. Stockfish `1320` (20g) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 1 (`50k`)** | `50k` FENs (`depth=6`) | `10` ep, `B=32` | `3.0470` *(best)* / `4.0202` *(last)* | `0.1435` / **`0.1296`** | `20.52%` / `16.74%` | `80.7%–82.3%` | **`+0 =0 -20` (`0.0%`)** |
| **Run 2 (`500k`)** | `50k` (`depth=6`) + `450k` (`nodes=1500`) | `1` ep (`B=32`) + `3` ep (`B=128`) | **`2.3814`** | **`0.0716`** | **`34.96%`** | **`98.7%`** | **`+4 =2 -14` (`25.0%`, ~1,130 Elo)** |

### Key Observations from Run 1 & Run 2
- **Policy Overfitting vs. Value Generalization:** On `50k` over 10 epochs, `a1`/`a2` cross-entropy memorized the training set (`val_loss` rose `3.05 → 4.02`) while `val_win_mae` kept improving (`0.1435 → 0.1296`). Saving `best` by `val_win_mae` (the Blue head that actually plays `0-ply`) fixed checkpoint selection.
- **Scaling `50k → 500k`:** Cut `val_win_mae` nearly in half (`0.1296 → 0.0716`), doubled `green_top1` (`16.7% → 34.96%`), pushed raw unmasked legal move generation to **`98.7%`**, and produced the first real wins/draws against Stockfish `1320`.

---

## 4. Weight Inspection & Blunder Diagnosis (`raypher_4M_best.pt`)

### What the Weights Learned
- **2D Chessboard Topology (`square_pos`):** Cosine similarity from `d4` (`+1.00`) spontaneously formed a 2D spatial neighborhood (`+0.41..+0.50` on adjacent squares, `+0.17..+0.44` along rank/file, `-0.28..-0.38` at distant corners) with zero hardcoded 2D coordinates.
- **MoE Load Balance (`AuxLossFreeMoE`):** Target load `0.50` (`top_k=2/4`); `L1–L5` sit at **`0.470–0.535`**, `L0` at `0.408–0.658`—zero expert collapse.
- **Conditioning:** `wqkv` singular values stay tight (`0.36..2.99`), and sigmoid head gates sit at `0.48–0.56`.

### Why It Still Loses 14/20 Games (`10`-Game Trace + Tactical Probes)
- **Game Trace:** In 10 instrumented games vs. Stockfish `1320`, the model regularly built winning positions (`+7.45` pawns in G03, `+1.97` in G05, `+10.1` win in G10, 118-ply draw in G01), but **`8/10` first blunders occurred in the middlegame (`plies 18–35`)** via single-move tactical hangs (`Bf5`, `Nxf7`, `axb4`, `Qxc7`, `Na4`).
- **Tactical Probes:**
  - *Free Queen (`c3d5` / `e4d5`):* Nailed it (`Blue=0.960`, `Green=16.86`).
  - *Smothered Mate-in-1 (`e5d3#`):* Missed it (`Blue=0.625`), preferring generic safe knight retreats (`e5g6=0.957`, `e5g4=0.948`).
- **Root Causes:**
  1. **Value Compression at the Top:** When already ahead, `Win%` compresses `+400 cp`, `+600 cp`, and `Mate-in-1` into the top bins (`0.95–0.998`), so without abundant forced-mate examples the `4M` head doesn't separate `0.998` mates from `0.95` retreats.
  2. **Dataset Proportions & Shallow Labeling:** Random game FENs are `~70%+` quiet moves, starving the `500k` set of sharp tactical junctions; and `nodes=1500` is shallow enough to miss 2–3 ply tactics.

---

## 5. Next-Step Conclusions (Data Mix, Not Sequential Phases)

- **Avoid Sequential Phase Training (`Opening → Middlegame → Endgame`):** Sequential phases cause catastrophic forgetting across gradient descent. Keep **IID random shuffling** in every batch.
- **Fix Stratified Dataset Mix (`9M` / `25M` & Next `4M` Test):**
  - **~10% Openings:** Plies `6–16` (drop plies `1–5`).
  - **~50% Sharp Middlegames:** Plies `17–50`, oversampling high-swing junctions (`Win%(a1*) - Win%(a2*) > 0.10`).
  - **~20% Endgames:** Positions with `<= 12` pieces.
  - **~20% Tactical Puzzles & Mates:** `Lichess/chess-puzzles` (Mate-in-1/2, smothered mates, pins, sacrifices) labeled with `MultiPV<=256` at **`nodes=5000–10000`**.
- **Optional Cooldown Annealing:** Shift batch weights toward `35% puzzles / 35% sharp middlegames / 25% endgames / 5% openings` only during the final `10–15%` of training at low cosine LR.

---

## 6. Literature Findings: Dual-Capability Bottleneck, Google Brute Force & Beyond Search-Imitation

### `dual_capability_bottleneck_2603.29761.pdf` (*Tracking vs. Deciding*)
- **Core Bottleneck ($P \le \min(T, Q)$):** Effective playing strength $P$ is capped by the weaker of **State Tracking ($T$)** (legal moves / board state) and **Decision Quality ($Q$)** (move strength). A single tracking blunder loses the game even when $Q$ is strong (pp. 1–3, 8).
- **Diversity–Quality Paradox (Why High-Elo Filtering Fails):** Filtering out low-rated games (`Bullet 2500+` / `Blitz 2200+`) improved Opening Top-1 (`+3.8pp`), but nearly doubled illegal moves (`1.06% → 1.82%`) and **collapsed middlegame (`-3.6pp`) and endgame (`-6.4pp`) accuracy** (Table 6, p. 9). Even scaling to `58M` on pure `2000+` data lost `0–9–11` to the `28M` all-Elo baseline.
- **Weighting > Filtering:** Keep full all-Elo positional diversity (plus `1–5.8M` Lichess puzzles, p. 7) and **re-weight** gradients (`linear r=20` sweet spot, `120M` → Lichess bullet `2570`) rather than discarding low/mid-Elo boards.
- **Spatial Inductive Bias Required for FENs (`V4.0`):** A pure FEN Transformer without spatial inductive bias lost `0–8–2` to the sequence baseline (p. 25), validating `RAYPHER-CHESS-V1.0`'s 2D `square_pos` + `SmolgenBias` design.
- **Extra Advantage in `RAYPHER-CHESS-V1.0`:** Because Stockfish labels every board's `K=16` moves, even chaotic `1,200` Elo boards receive grandmaster-level targets—allowing us to keep full Elo diversity while up-weighting sharp middlegames (`ΔWin% > 0.10`), endgames (`<= 12` pieces), and `Lichess/chess-puzzles`.

### Contrast with `deepmind_searchless_chess_2402.04494.pdf` & `beyond_search_imitation_2608.27757.pdf`
- **Google DeepMind (`2402.04494`):** Countered middlegame/tactical errors via brute-force scale (**`10M` games = `530M` boards / `15.3B` Stockfish `50ms` action-values**) rather than stratified data mixing; also mapped all mates to `100%` (which `RAYPHER-CHESS-V1.0` improves with Mate-Distance Decay).
- **Beyond Search-Imitation (`2608.27757`):** Confirms that supervised imitation suffers from middlegame **covariate shift** and warns that fine-tuning on puzzles *alone* sheds **~260 Elo** (p. 1)—reinforcing that puzzles must be mixed (`~20%`) inside an IID-shuffled dataset, followed by Forward-KL Self-Play RL at `25M`.

---

## 7. Literature Findings: `stop_regressing_hl_gauss_2403.03950.pdf` (HL-Gauss & MoE Scaling)

### Key Findings from the Paper
- **Exact Chess & MoE Recipe (pp. 8, 11, 24):** Replacing DeepMind's one-hot targets with **HL-Gauss (`m = 128` bins on `[0, 1]`, `σ / ς = 0.75`)** outperformed one-hot across `9M`, `137M`, and `270M` on the 10K Lichess Puzzle suite (closing ~70% of the gap to AlphaZero w/ MCTS). With SoftMoE (§4.2.1, Fig. 5), HL-Gauss gave a constant `~30%` IQM gain over `MoE + MSE` across `1 → 8` experts with no extra MoE-specific HL-Gauss tuning.
- **Gaussian Window Width (`6 · σ / ς`, p. 6):** `99.7%` of the HL-Gauss target mass spans `~4.5–6` neighboring bins (`6 × 0.00586 = 0.035` on `[0, 1]` at `m = 128`).
- **Absolute `σ` & Label Noise (p. 13, §5.1.2):** The optimal *absolute* `σ` is independent of bin count `m` and depends on target precision/noise. Under noisy targets, HL-Gauss degrades slower than MSE/one-hot due to neighboring-bin smoothing.

### Before vs. After Reading `2403.03950`

| Question | What We Thought Before | What We Found After |
| :--- | :--- | :--- |
| **Why `0.957` safe move vs. `0.625` Mate-in-1?** | Thought `Mate-Distance Decay` (`0.965–0.998`) alone separated forced mates from `0.960` centipawn wins. | `6σ = 0.035` means `0.960` (bin 122) and `0.998` (bin 127) **overlap in Gaussian tails**—without abundant puzzle/mate examples, the top bins blur together. |
| **Did `MoE + HL-Gauss` need special tuning?** | Wondered if our `AuxLossFreeMoE` + `HLGaussLoss` had a missing hyperparameter mismatch. | No—`σ/ς = 0.75, m = 128` is already their exact Chess/MoE recipe; scaling from `4` → `8` experts (`9M`/`25M`) is what unlocks the MoE curve (Fig. 5). |
| **Did `nodes=1500` hurt HL-Gauss?** | Thought `1500`-node labels might break HL-Gauss convergence. | HL-Gauss is noise-tolerant (Fig. 14), which is why `4M` still reached `0.0716` MAE; however, `σ/ς = 0.75` was tuned for clean `50ms` Stockfish 16, so `nodes=5000–10000` is cleaner for `9M`/`25M`. |

---

## 8. Literature Findings: `learned_lookahead_chess_2505.21552.pdf` (Learned Look-Ahead)

### Key Findings from the Paper
- **Backward-in-Time Late Heads (pp. 6, 8):** In Leela's `15`-layer (`109M`) 64-square Transformer trained with 4M Lichess puzzles, late-layer attention heads (`L11–L13`: `L12H12`, `L12H17`, `L13H3`) route information *backward in time* from future destination squares (up to 5–7 moves ahead) to the 1st move's target square.
- **Checkmate-Specific Heads (pp. 2, 8, 26):** `L12H12` activates specifically on checkmate puzzles (`M112`) and barely responds on non-checkmate positions (`N112`).
- **Destination-Square Focus (p. 6):** Look-ahead signals are stored primarily on destination squares rather than starting squares—validating our `BilinearPolicyHead` and `SequentialMTPBlock` (`MOVED_TO` injection).

### What We Didn't Account For (`4M` Run)
1. **Depth & Head Budget (`6L × 4H = 24` heads):** `4M` was too shallow and had too few heads for late layers to specialize in multi-ply look-ahead (`9M` doubles to `48` heads across `8` layers; `25M` has `80` across `10` layers).
2. **Missing Puzzle/Mate Supervision:** Without dedicated forced-mate puzzles in the `500k` set, checkmate-specific heads had little signal to form—explaining `e5d3#` (`0.625`) vs. `e5g6` (`0.957`).
3. **Prefix-Only Look-Ahead:** Because our `[from, to, <|q|>]` suffix only attends to the cached `64`-square prefix (`3 × 67`), all multi-ply look-ahead must occur inside the `64`-square prefix layers—making prefix depth/head count and puzzle density critical.

---

## 9. Literature Findings: `chessformer_2605.19091.pdf` (Chessformer, ICLR 2026)

### Key Findings from the Paper
- **Unified 64-Square Blueprint (pp. 2, 4–5):** An encoder-only Transformer over `64` square tokens (`12`-dim piece one-hot, flipped to side-to-move) paired with a `64×64` source-destination policy head added **`+100` Elo** to Leela Chess Zero (winning TCEC Cup 11 and Swiss 6 & 7 over Stockfish) and hit **`57.1%`** human move-matching accuracy on MAIA-3 (`79M` params).
- **Division of Labor Between GAB (`Smolgen`) and Dot-Product Attention (pp. 3, 10, Table 3):**
  - **GAB (`Smolgen`):** Encodes square-specific **geometric piece rays** (between-position correlation `0.770`, within-position `0.005`), shifting from wide piece movement in early/middlegame to king movement in endgames.
  - **Dot-Product Attention (`Q·K`):** Encodes **semantic piece importance** (within-position correlation `0.816`), e.g. highlighting pinned/attacked pieces along GAB's rays.

### Differences to Note for `9M` / `25M`
1. **Policy Projection Depth (p. 5):** Chessformer projects `W_from` and `W_to` to full `d_model`, whereas our `BilinearPolicyHead` uses `d_head = 64`.
2. **Full `[64, 64]` Dynamic GAB:** Our `SmolgenBias` modulates `pa` with a `[B, H, 64, 1]` per-query-square scale rather than generating a full `[B, H, 64, 64]` dynamic bias matrix.

---

## 10. Literature Findings: `beyond_search_imitation_2608.27757.pdf` (Prior-Directed Self-Play RL)

### Key Findings from the Paper
- **Forward-KL (`KL(π_base || π_θ)`) > Reverse-KL / Entropy (pp. 3–5, Fig. 2):** Unregularized self-play collapses onto one opening line (`0.07×` at mate-in-5); entropy bonus wastes exploration on losing moves; reverse-KL concentrates ~2× harder and drops hard solutions; **forward-KL** is mass-covering and lets the policy explore beyond the prior while keeping promising moves alive.
- **Single-Step Self-Play RL (pp. 8–9, Algorithm 1):** No full rollouts—uses parallel self-play transitions `(s, a, s')`, an EMA critic `v_ema(s')`, entropy-adaptive temperature `τ(s) = H(p_ema(s))`, and 1-step TD advantage. Raised 100K-puzzle accuracy (`93.9% → 94.9%`) and Mate-in-4 (`77% → 81%`) in ~2,000 steps.
- **Puzzle-Only Fine-Tuning Trap (p. 1):** Fine-tuning on puzzles *alone* sheds **~260 Elo** in real play (*"a better puzzle-solver is not thereby a stronger player"*).

### How It Contrasts with `RAYPHER-CHESS-V1.0`
1. **1-Pass Policy + State-Value Critic vs. `K`-Move Action-Value (`Blue`):** `2608.27757` plays `0-ply` from a single-pass policy head with a state-value critic, whereas `RAYPHER-CHESS-V1.0` plays `0-ply` from `K` suffix passes on the Blue `Q(s,a)` head.
2. **Smooth MCTS Visit-Count Prior vs. One-Hot `pv_a1`:** Their `π_base` came from exploratory MCTS visit counts, whereas our Green head is trained on one-hot Stockfish `#1` (`pv_a1`)—so Stage 3 Forward-KL should use `softmax(Q_base / τ)` or a softened prior.
3. **Covariate Shift from Pure SL:** Confirms Stage 1 supervised learning alone leaves middlegame covariate shift, motivating Stage 2 (Self-Play DAgger) and Stage 3 (Forward-KL Self-Play RL) at `25M`.
4. **Puzzle Mixing Constraint:** Puzzles must be mixed (`~20%`) inside full-game IID batches rather than used for standalone fine-tuning.

---

## 11. Literature Findings: Scion Width & Depth LR Transfer (`2502.07529` & `2611.15291`)

- **Width Invariance (`2502.07529`, pp. 5–6):** Spectral Newton-Schulz LMO scaled by $\sqrt{d_{\text{out}} / d_{\text{in}}}$ makes the optimal hidden-layer LR independent of `d_model` width (`256 → 384 → 512`), which `optimizer.py` already implements.
- **Depth LR Transfer (`2611.15291`, pp. 8–9, Table 1):** For standard residual blocks ($\alpha = 0$), hidden-layer Scion LR scales as $L^{-1}$ while embedding/head LRs stay constant:
  - **`4M` (`L=6`):** `--lr-scion 1e-3`
  - **`9M` (`L=8`):** `--lr-scion 7.5e-4` (`1e-3 × 6/8`)
  - **`25M` (`L=10`):** `--lr-scion 6e-4` (`1e-3 × 6/10`)

---

## 12. Chessformer + Complete Scion + Stratified `438k` Ablation (`4M`, `5.14M` Params)

- **Setup:** `head_dim=32` (`8H`), shared-template `GAB`, `α=1` residual scaling (`1/L = 1/6`), split-QKV `ScionHybridV3`, soft `MultiPV` Green loss ($\tau_{\text{sf}}=0.15$), `438,046` stratified FENs (`nodes=5000`), `3` epochs (`10,266` steps, `B=128`), `50,000`-FEN val set (`nodes=5000`).
- **Results (`raypher_4M_best.pt`):**
  - **Green Policy (`logits_a1`):** `green_top1 = 31.38%`, **`99.0%` Free-Gen Legality**, nailed both Free Queen (`e4d5`/`c3d5`) and Smothered Mate-in-1 (`e5d3#`) `#1`, and scored **`+2 =1 -7 (25.0%)`** vs Stockfish `1320` in 10 games using a **single 1-pass prefix forward** (matching the previous 27k-step Blue model with `~2.7×` fewer steps).
  - **Blue Value Head (`value_logits`):** Lagged at `val_win_mae = 0.1130` (`+0 =1 -19` vs SF `1320`) because `res_scale = 1/6` shrank `<|q|>` suffix updates and gradients `6×` relative to `lr_scion = 1e-3`.
- **Fix Applied:** Changed `res_scale` to `6.0 / cfg.n_layers` (`1.0` at `4M`, `0.75` at `9M`, `0.60` at `25M`) so Blue learns at full speed at `4M` while preserving $\alpha=1$ depth transfer.

---

## 13. Validated `4M` (`5.14M` Params) with `res_scale = 6/L` + Stratified `438k` (`nodes=5000`)

- **Training:** `3` epochs (`10,266` steps, `B=128`, `~52 min/epoch`) from scratch on `438,046` stratified FENs (`nodes=5000`), evaluated on `50,000` test FENs (`nodes=5000`).
- **Offline Metrics:** `val_loss = 2.4251`, `val_win_mae = 0.0778`, `green_top1 = 32.14%`, `Green Free-Gen Legality = 99.0%`.
- **Match Results (`0-ply`, 20 games each):**
  - **vs. Stockfish `1320`:** **`+3 =6 -11` (`30.0%`, `~1,175` Elo)** (vs. `25.0%` yesterday; losses dropped `14 → 11`).
  - **vs. `raypher_4M_prev_best.pt` (`27,340` steps, `6.96M`):** **`+10 =10 -0` (`75.0%`, `+191` Elo)** — **undefeated** in ~2.7× fewer steps and 26% fewer parameters.

---

## 14. Deep Weight Analysis, 20-Game Blunder Audit & 3-Mode Inference Ablation (`4M`, `5.14M` Params)

### Weight & Representation Audit (`raypher_4M_best.pt`)
- **Piece Hierarchy (`square_proj` L2 norms):** Naturally ordered `Q/q (2.60) > R/r (2.55) > B/b (2.44) > N/n (2.44) > P/p (2.37) > EP (2.26) > Castling (1.72)`.
- **2D Spatial Geometry (`square_pos` from `d4`):** Adjacent ring `+0.40..+0.50`, rank/file rays `+0.21..+0.48`, distant corners `-0.31..-0.38`.
- **MoE & Split `Q/K/V` Conditioning:** `L0–L5` expert loads balanced (`0.41–0.59`, target `0.50`); split `Q/K/V` singular values bounded at `0.00..1.38` (`gate_sig` `0.48–0.52`).
- **Tactical Probes:**
  - *Free Queen (`c3d5`):* Blue `0.955` (`e4d5` `0.959`), Green `12.48` (`#1`), Blend `0.987` (`#1`).
  - *Smothered Mate-in-1 (`e5d3#`):* Green nailed `#1` (`13.11`), while Blue gave `0.515` vs. `e5g6` (`0.940`) and Blend `0.548`.
  - *Endgame Promo (`e7e8q`):* Blue tied 3-way at `0.954` (`e1f1`, `e1d2`, `e7e8q`), Green tied `e7e8r/q/n` at `10.2`, Blend broke the tie to **`e7e8q` (`0.973` `#1`)**.

### 20-Game `startpos` Blunder Audit vs. Stockfish `1320` (`blue`)
- **Blunder Phases:** `1` opening (`5%`), **`18` middlegame (`90%`)**, `1` endgame (`5%`).
- **Winning-Conversion Failure:** `8 / 19` non-wins reached `peak_cp >= +200` (including `+924` in G19, `+807` in G20, `+755` in G10) before `0.954` Blue saturation led to shuffling draws or middlegame hangs.

### 3-Mode Paired-Seed Inference Ablation (`20` games/mode, `10W / 10B`, vs. Stockfish `1320`)

| Mode | W - D - L | Score % | Est. Elo | Thrown Wins (`peak >= +200`) | Open / Mid / End | Avg Speed (`ms/move`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`blue`** | **`+8 =3 -9`** | **`47.5%`** | **`~1303`** | **`6`** | `5 / 14 / 0` | `105.03` |
| **`green`** | `+3 =0 -17` | `15.0%` | `~1019` | `11` | `3 / 15 / 2` | `80.45` |
| **`blend`** | `+3 =2 -15` | `20.0%` | `~1079` | `12` | `1 / 18 / 1` | `101.75` |

- **Conclusion:** On diverse 2-ply openings, `blue` (`5.14M`) is already **`~1,303` Elo** (`47.5%` vs. SF `1320`). Blending `0.10 * softmax(green)` hurt `blue` (`47.5% → 20.0%`, thrown wins `6 → 12`) because `0.10` (`10%` `Win%`) lets `green` (`15.0%`) override `blue` on non-tied middlegame moves. Keep **`blue` pure** (or use at most `1e-3` only on `0.95+` ties) and scale to **`9M`**.

---

## 15. `v1.2-PureBlue` Ablation (Epoch 3 Paired Comparison vs. `v1.1`)

- **Setup:** Omitted `policy_head` & `mtp_block` (`4.52M` params), applied `HL-Gauss` support `[-0.02, 1.02]` with `sigma_ratio = 0.55`, trained `3` epochs (`10,266` steps on a 6-epoch cosine schedule, stopped at `lr_s = 0.58`) on `438k` stratified FENs.
- **Side-by-Side (`20` paired 2-ply seeds vs. Stockfish `1320`):**
  - **`v1.1` (`5.14M`, Green `0.2` + MTP):** `val_win_mae = 0.0778` | **`+8 =3 -9` (`47.5%`, `~1,303` Elo)** | Thrown Wins `6` | Open/Mid/End `5/14/0`
  - **`v1.2-PureBlue` (`4.52M`, Pure Blue):** `val_win_mae = 0.1274` | **`+0 =0 -20` (`0.0%`)** | Thrown Wins `10` | Open/Mid/End `4/16/0`
  - **Head-to-Head (`v1.2-PureBlue` vs. `v1.1`):** `+0 =7 -13` (`17.5%`).
- **Two Clear Conclusions:**
  1. **HL-Gauss `[-0.02, 1.02], σ/ς=0.55` worked:** It broke the `0.954` Endgame Promo tie cleanly (`e7e8q=0.945 #1` over `e7e8r=0.932` and `e1d1=0.919`) and raised `e5d3#` (`0.515 → 0.652`).
  2. **Removing Green + MTP hurt the trunk:** Without per-square `a1`/`a2` supervision (and stopping at `lr_s=0.58`), `val_win_mae` stayed at `0.1274`, causing `10` thrown wins. Keep `HL-Gauss [-0.02, 1.02], σ/ς=0.55` **with** a lightweight Green (`0.05` weight, `d_head=64`) + MTP going forward.


---

## 16. Zero-Training Gradient Diagnostic (`5.14M` Fresh Init vs. `v1.1`)

- **Setup:** `16` batches (`B=128`, `bfloat16` autocast on `mps`) from `data/labeled_stratified`, computing separate `torch.autograd.grad` for unweighted `loss_av`, `loss_bc`, and `loss_mtp` w.r.t. the shared 64-square trunk (encoder blocks + shared GAB, excluding heads).
- **Results (`v1.1`, `raypher_4M_best.pt`):**
  - `cos(g_av, g_bc) = +0.0126` | `cos(g_av, g_mtp) = -0.0082` (nearly orthogonal; no destructive trunk conflict)
  - Gradient norm ratios: `||g_bc|| / ||g_av|| = 0.740`, `||g_mtp|| / ||g_av|| = 1.680`
  - Implied `w_bc = alpha * ||g_av|| / ||g_bc||`: **`0.3379`** (`alpha = 0.25`) to **`0.4731`** (`alpha = 0.35`) $\to$ calibrated `v1.2-Final` to **`w_bc = 0.35`**, **`w_mtp = 0.10`**.

---

## 17. `v1.2-Final` (`5.15M`, 3 Epochs Full Cosine) Results

- **Setup:** `v1.1` backbone (`head_dim=32`, shared-template GAB, Complete Scion $\alpha=1$ + split-QKV NS, `AuxLossFreeMoE`) + `w_bc = 0.35`, `w_mtp = 0.10`, `HL-Gauss [-0.02, 1.02]` (`sigma_ratio = 0.75`), and `4,192`-slot promotion head (`promo_head`, verified `grad.abs().sum() = 16.6986 > 0` pre-launch).
- **Checkpoint:** `checkpoints/raypher_5M_v1_2_final_best.pt` (`438,046` train / `50,000` val FENs, `B=128`, `10,266` opt steps, `lr_scion=1e-3`).
- **Epoch Trajectory vs. `v1.1`:**
  - **Epoch 1 (`3297.7s`):** `val_win_mae = 0.1412` (vs `v1.1` `0.1571`), `green_top1 = 27.52%` (vs `24.85%`).
  - **Epoch 2 (`3451.9s`):** `val_win_mae = 0.0871` (vs `v1.1` `0.0929`), `green_top1 = 32.47%` (vs `30.60%`).
  - **Epoch 3 (`3289.8s`):** `val_win_mae = 0.0730` (vs `v1.1` `0.0778`), `green_top1 = 33.70%` (vs `32.14%`), `99.9%` Green free-gen legality.
- **Match Results (`eval_harness.py`, pure `argmax` Blue + 3-fold clamp):**
  - **vs. Stockfish `1320` (`20` games):** **`+9 =1 -10` (`47.5%`)**
  - **vs. `v1.1` (`raypher_4M_best.pt`, `20` games):** **`+10 =10 -0` (`75.0%`, undefeated)**

---

## 18. Deep Weight, Spectral, Calibration & Stockfish `1320` Autopsy (`v1.2-Final` vs. `v1.1`)

- **Spectral Health (`L0–L5`, `fp32`):** **`NONE`** flags across all `Q/K/V/O`, `sh_w13/sh_w2`, and `exp0..3` matrices in both `v1.1` and `v1.2-Final` ($\sigma_1 \in [0.90, 1.72]$, stable rank `20%–36%` of `min(m, n)`, condition $\sigma_1 / \sigma_{\text{med}} \in [1.8, 3.1]$).
- **MoE Expert Load (`32` val batches `B=128`):** `norm_ent` `0.8085–0.9441`, `expert_bias` in `[-0.156, +0.127]`, no dead experts (`>= 1.0%`), though `L0.E2` (`1.4%`, `bias=-0.156`) and `L2.E1` (`1.0%`, `bias=-0.070`) showed starvation.
- **Promotion Head & GAB:** `promo_head` weight norms (`N=2.424, B=2.401, R=2.112, Q=1.990`) with distinct cosines (`0.663–0.864`); `shared_posenc (4096, 32)` `norm=17.682`, `std=0.0488`.
- **5-Band Tail Calibration (`50,000` Val FENs):** `v1.2-Final` beat `v1.1` in every band:
  - `[0.00–0.05]`: MAE `0.0353 → 0.0299` | `[0.05–0.20]`: `0.0943 → 0.0872` | `[0.20–0.80]`: `0.0928 → 0.0913` | `[0.80–0.95]`: `0.2045 → 0.1966` | `[0.95–1.00]`: `0.0857 → 0.0766` (`pred_mean` `0.8748 → 0.8839`).
- **4 Tactical Probes (`v1.2-Final` Blue Top-3):**
  - *Free Queen:* **`e4d5=0.958, c3d5=0.957`** (`#1`, broke `0.954` cap) | *Smothered Mate (`e5d3#`):* `e5g6=0.959, g7h6=0.958, e5f7=0.958` | *Knight Fork:* `f1b5=0.521` | *Endgame Promo (`e7e8q`):* `e2f3=0.948, e2d3=0.948`.
- **Paired `20`-Game `2`-Ply Stockfish `1320` Autopsy (Seed `42`):**
  - **`+5 =4 -11` (`35.0%`, `~1,212` Elo)** | `ACPL = 119.8 cp` | `Avg Speed = 113.22 ms/move` | `Thrown Wins (peak_cp >= +200) = 7` (up to `+1013 cp` in `G03`, `+953 cp` in `G11`) | `Blunder Phase Split = Open: 3, Mid: 8, End: 0`.

---

## 19. Two Non-Scaling Bottlenecks Identified (Logic & Math Invariant Audit)

1. **Ground-Truth Label Compression (`label_stockfish.py`):**
   - Non-mate `cp` was hard-clamped to `[0.04, 0.96]` and stored in `float16` (`p95 = p99 = 0.959961` across `labeled_train`, `labeled_stratified`, and `labeled_test`), crushing every advantage `>= +553 cp` onto the identical `0.96` label and explaining why `e7e8q` tied with `e2f3` when already winning. Existing `labeled_*` memmaps do not store raw `cp`/`mate`.
2. **`AuxLossFreeMoE` Suffix Overwrite & `softmax` Saturation (`model.py`, `optimizer.py`):**
   - `RaypherChessV1.forward()` ran `forward_prefix_only` (`64*B` board tokens) then `forward_suffix_only` (`B*K*3` move-suffix tokens), overwriting `self.last_load` with suffix-only loads before `ScionHybridV3.step()`. Combined with `softmax` saturation (`logits` spread `7.15–10.59`) and `bias_lr = 1e-3`, `L0.E2` stayed starved (`1.4%` load, `-0.156` bias).
- **Verified Clean Invariants:** `forward()` vs. `prefix+suffix` max abs diff `= 0.00e+00` (`value_logits` and `logits_a1`); canonical POV / `ep_sq` / castling parity `100%` consistent; Scion (`40` trunk tensors / `54` views) vs. AdamW (`90` tensors) cleanly partitioned with matching cosine `lr_scale`.

---

## 20. Pre-`9M` Fixes Applied & Verified (No Training Run Started)

1. **MoE Load Accumulation & Sigmoid Gating (`model.py`, `optimizer.py`):**
   - Replaced `last_load.copy_` with non-persistent `_load_sum` / `_token_count` buffers accumulating token-weighted loads across prefix + suffix + `grad_accum` micro-batches, consumed and zeroed in `ScionHybridV3.step()` with `bias_lr = 3e-3`.
   - Added `moe_use_sigmoid: bool = False` to `ModelConfig` (default `False` keeps `v1.1` / `v1.2-Final` backward-compatible; `True` enables DeepSeek-V3 `sigmoid` routing).
2. **Promotion Parity & Eval Edge Cases (`train.py`, `loss.py`, `eval_harness.py`):**
   - `evaluate()` now passes `cand_from`, `cand_to`, `is_black`, `cand_promo` to `loss_fn` for soft-MultiPV parity and maps `val_top1` promotion ground-truths to `4096..4191`.
   - `loss.py` masks `pv_a2_target >= logits_a2.size(-1)` to `-1` and guards all-`-1` batches (`(pv_a2_target >= 0).any()`) against `NaN`.
   - `eval_harness.py` computes `best_non_rep` strictly over non-repeating moves, requires `m.promotion is None` for `g < 4096` legality, and passes `green_weight = 0.35` for `v1.2-Final`.
3. **Future Labeler Upgrades (`label_stockfish.py`, `build_stratified_mix.py`):**
   - Switched `_score_to_win_prob` to Lichess curve `1.0 / (1.0 + math.exp(-0.00368208 * cp))` clamped `[0.010, 0.990]`, with winning mates in `[0.991, 0.999]` and losing mates in `[0.001, 0.009]`.
   - Added raw `cand_cp` (`int16`) + `cand_mate` (`int8`), upgraded `K=16` sampling to `top-8 + 8 random`, added `(board_ids, is_black, castling, ep_sq)` deduplication in `build_stratified_mix.py`, and set `pv_a2 = -1` when `a1_pv[1].promotion is not None` (since `promo_head` only covers friendly Rank 7).
4. **Verification Gates Passed:**
   - `v1.1` (`4096`) and `v1.2-Final` (`4192`) load and forward cleanly; `grad_accum=2` MoE `tok_cnt=896` resets to `0.0` with `bias=0.0030`; train vs. eval `loss_fn` diff `= 0.0`; synthetic promo `val_top1 = 100.0%`; `_score_to_win_prob` strictly monotonic across `Mate(-1) .. Mate(+1)`; opponent promo `pv_a2` maps to `-1` with `loss_a2=0.0000` and `finite=True`.


---

## 21. `v1.2.1` (`5.15M`, `454,880` FENs `labeled_stratified_v2`, `moe_use_sigmoid=True`)

- **Dataset (`labeled_stratified_v2`, `454,880` FENs / `labeled_test_v2`, `50,000` FENs):** Lichess `[0.010, 0.990]` curve + `top-8 + 8` sampling, `0` NaNs, `0` internal duplicates, `0` train/test overlap.
- **Epoch 3 Val (`50k` `labeled_test_v2`):** `val_win_mae = 0.0662` (vs `v1.2-Final` `0.0730`), `green_top1 = 32.36%`.
- **MoE Load Balance (`32` batches `B=128`):** Starvation completely fixed (`min/max = 12.3%–36.9%`, `norm_ent = 0.9531–0.9937`). Observed `L0` common-mode bias drift (`mean = +1.435`) due to uncentered `torch.sign` updates.
- **20-Game Paired 2-Ply Eval (`seed 42`):**
  - **vs. `v1.2-Final`:** **`+5 =11 -4` (`52.5%`, `+17` Elo)** (`eval_harness.py` `startpos` had shown `+0 =10 -10` from repeating 1 lost line 10×).
  - **vs. Stockfish `1320`:** `+2 =6 -12` (`25.0%`, `~1,129` Elo), `ACPL = 123.2 cp`, `Green Legality = 99.90%` (`1016/1017`).

---

## 22. `v1.2.2` (`5.15M`, Zero-Mean MoE Bias + Sharp `cp/400` Labels)

- **Changes (`ca81a14`):** Centered `expert_bias` (`m.expert_bias.sub_(m.expert_bias.mean())`) in `optimizer.py`; remapped `v2` $\to$ `v2_sharp` via `0.010 + 0.980 / (1 + 10**(-cp / 400))` + mates in `[0.001, 0.009]` / `[0.991, 0.999]`, restoring `[0.00–0.05]` (`33.15%`) and `[0.95–1.00]` (`8.96%`) tails.
- **Epoch 3 Val (`50k` `labeled_test_v2_sharp`):** `val_win_mae = 0.0682`, `green_top1 = 33.42%`, **`2k` SF Top-1 = `38.75%`** (vs `v1.2-Final` `35.80%`), `[0.95–1.00]` MAE **`0.0557`** (vs `0.0887`).
- **MoE Health:** `bias_mean = +0.0000` on all `L0–L5` (`range [-0.046, +0.047]`), `norm_ent = 0.9505–0.9961`.
- **Valid Probes:** Free Queen `e4d5=0.9796`, True Promo (`8/4P1k1/8/8/8/8/4K3/8 w - - 0 1`) `e7e8q=0.8985 #1`, True Smothered Mate (`6k1/5ppp/8/8/8/3n4/6PP/6RK b - - 0 1`) `d3f2#=0.9843 #1`.
- **Match Results:**
  - **Paired 20-game H2H vs. `v1.2-Final`:** **`+9 =7 -4` (`62.5%`, `+89` Elo)**, `100.00%` Green legality.
  - **`180`-Game `eval_harness.py` vs. Stockfish `1320`:** **`+64 =29 -87` (`43.6%`, `~1,275` Elo)**, `99.4%–99.8%` Green legality.
  - **7-Loss Paired Autopsy:** `5 / 7` fatal blunders were **`1-Ply Hang`s** (`4` in deep endgames after reaching `+352` to `+9999 cp`).

---

## 23. Inference-Time 1-Ply Top-4 Self-Critic (Zero Retraining)

- **Mechanism (`eval_harness.py --critic-top-m 4`, `fd2558a`):** Batches the Top-4 0-ply candidate opponent replies into 1 `rank_legal_moves_0ply` critic pass (`1 - max_j win_prob(opp_reply_j)`), catching `1-Ply Hang`s at `~222–241 ms/move`.
- **Results (`v1.2.2` + `--critic-top-m 4`):**
  - **vs. Stockfish `1320` (`5` games):** **`+5 =0 -0` (`100.0%`)** at `241.1 ms/move`.
  - **vs. Stockfish `1500` (`20` paired 2-ply games):** **`+5 =4 -11` (`35.0%`, `~1,392` Elo)** at `221.7 ms/move`.

---

## 24. `v1.2.3-DAgger` (True 0-Ply Blunder-Replay Fine-Tuning) & Combined Eval

- **Setup:** Harvested `1,949` unique blunders (`>= 150 cp` drop, `0` test leaks) from `200` diverse `2`-ply games (`seed 123`), labeled at `nodes=5000`, mixed `20%` blunders + `80%` `labeled_stratified_v2_sharp` (`100k` FENs), and warm-started `v1.2.2` for `2` epochs (`lr_scion=3e-4, lr_adam=2e-4`).
- **0-Ply Results (`raypher_5M_v1_2_3_dagger_best.pt`, `~115 ms/move`):**
  - **`val_win_mae = 0.0650`** *(lowest yet)* | `ACPL = 104.5 cp` *(lowest yet)* | Thrown wins cut `12 → 5`.
  - **Paired 20-game H2H vs. `v1.2.2`:** **`+6 =9 -5` (`52.5%`, `+17` Elo)**.
  - **Paired 20-game vs. Stockfish `1320`:** `+7 =3 -10` (`42.5%`, `~1,267` Elo).
  - **Option 1 (`v1.2.2` + Top-4 Critic) vs. Option 2 (`v1.2.3-DAgger` 0-ply):** `+14 =5 -1` (`82.5%`, `+269` Elo).
- **Combined (`v1.2.3-DAgger` + `--critic-top-m 4`):**
  - **vs. Stockfish `1320` (`20` games):** **`+15 =4 -1` (`85.0%`, `~1,621` Elo)**, `99.5%` Green legality.
  - **vs. Stockfish `1500` (`20` games):** **`+5 =2 -13` (`30.0%`, `~1,353` Elo)**, `99.4%` Green legality.

---

## 25. Mechanistic Interpretability Audit (`chessformer_lens`-Style)

- **Logit Lens (`L0–L5`, `BilinearPolicyHead`):** Smothered Mate (`d3f2#`) is already solved at **`L1`** (`#1` at `41%` Base / `50%` DAgger $\to$ `61%` / `69%` at `L5`); Free Queen (`e4d5`) and True Promo (`e7e8q`) crystallize at **`L5`**.
- **GAB vs. $QK^T$ (`GAB_std / QK_std`):** Geometric GAB dominates `L1–L2` (`1.25–1.29×`), then semantic $QK^T$ takes over at `L5` (`0.80–0.81`).
- **48-Head Ablation:** Identified specialized tactical circuits:
  - **`L0.H3` (Early Relay):** Ablation drops `d3f2#` (`-0.817` / `-0.889`), Knight Fork (`-0.484` / `-0.490`), and Free Queen (`-0.731` in DAgger).
  - **`L4.H7` $\to$ `L5.H7` (Terminal Tactical Evaluation):** Ablating `L5.H7` collapses `d3f2#` (`-0.953` / `-0.961`) and Free Queen (`-0.555` / `-0.538`).
  - **`L0.H5` $\to$ `L1.H5` (Dedicated Promotion Circuit):** Ablating `L1.H5` drops `e7e8q` (`-0.251` / `-0.266`).

---

## 26. Stage 3 Pure 0-Ply Decoding Optimization (`eval_stage3_decoding.py` on `v1.2.2`)

- **Formula (Strictly 0-Ply, Single Cached Forward Pass):** $S(a) = \mu(a) + \lambda \log P_{\text{green}}(a \mid s) - \alpha \cdot \sigma(a)$ over legal moves.
- **Live `100`-Game Stockfish `1320` Matches (`eval_harness.py` Protocol):**
  - `Fusion lam=0.050`: **`+45 =10 -45` (`50.0%`, `1,320` Elo, `+45` Elo)** @ `118.7 ms/move`
  - `Risk(all) a=0.10`: **`+41 =22 -37` (`52.0%`, `1,334` Elo, `+59` Elo)** @ `109.7 ms/move`
  - **`Comb l=0.080, a=0.05(all)`:** **`+51 =10 -39` (`56.0%`, `1,362` Elo, `+87` Elo)** @ **`107.3 ms/move`**
- **Extended `5,000`-FEN U-Curve Sweep (`--extend-lambda --sweep-only`):**
  - Pure Fusion ($\alpha=0$) `SF Top-1%` peaked at $\lambda=0.10$ (`39.00%`, vs `38.02%` Pure Blue and `37.46%` Pure Green); `Mean Regret` bottomed at $\lambda=0.12$–$0.22$ (`0.03469–0.03479`, vs `0.03927` baseline).
  - **#1 Combined Optimum:** **`l = 0.12, a = 0.08`** (`SF Top-1 = 38.94%`, `Mean Regret = 0.03467`, `Sev Blund = 4.08%`).
- **Additional `100`-Game Live Stockfish `1320` Verifications (Pure 0-Ply):**
  - `v1.2.2` + `l=0.12, a=0.08`: **`+48 =6 -46` (`51.0%`, `1,327` Elo, `+7.4 pp` / `+52` Elo)** @ `105.0 ms/move`
  - `v1.2.3-DAgger` + `l=0.08, a=0.05`: **`+49 =12 -39` (`55.0%`, `1,355` Elo, `+11.4 pp` / `+80` Elo)** @ `114.8 ms/move`
  - *(Conclusion: **`l=0.08, a=0.05`** remains the best live 0-ply setting across both `v1.2.2` `56.0%` and `v1.2.3-DAgger` `55.0%`.)*


---

## 27. `100`-Game Oracle Autopsy (`autopsy_100_games.py`, `v1.2.2` + `l=0.08, a=0.05`, 0-Ply)

- **Match Result vs. Stockfish `1320`:** **`+55 =12 -33` (`61.0%`, `~1,398` Elo)** *(200-game combined `Stage 3 (0.08, 0.05)` average: `+106 =22 -72`, `58.5%`, `~1,380` Elo)*.
- **Terminations:** `Win (55): 38 checkmates, 17 adjudication` | `Draw (12): 9 3-fold, 1 stalemate, 2 adjudication` | `Loss (33): 28 checkmates, 5 adjudication`.
- **Throw-Away Audit (`peak_cp >= +300`):** `17` `throwaway_loss` + `8` `throwaway_draw` (`25` total, costing **`+186` Elo** vs. `82.0%` / `~1,583` Elo); `15` `saved_game`s (`min_cp <= -300`).
- **Failure Attribution (`41` Failures):**
  - `A. Non-Scaling: Head Disagreement`: `4` (`9.8%`)
  - `B. Non-Scaling: Top-Bin Saturation / Endgame Shuffle`: `6` (`14.6%`)
  - `C. Borderline: 1-Ply Hang (Both Heads Blind)`: **`23` (`56.1%`)**
  - `D. Scaling / 0-Ply Horizon: Deep Tactical Refutation`: `8` (`19.5%`)
  - `E. Gradual Positional Outplay`: **`0` (`0.0%`)**

---

## 28. Bucket B Fix Ablation (`eval_stage3_bucket_b_fix.py`, 0-Ply)

- **Phase 1 Replay (`autopsy_v122_stage3.jsonl`):** Fixed `G03` (`+9999`, `h2h4 → e7e8` `checkmate_priority`), `G46` (`+9999`, `h6g6 → h6f4` `checkmate_priority`), and `G12` (`+9995`, `e2g2 → e2c2` `draw_veto+mate_tiebreak`).
- **Phase 2 Live `100`-Game Stockfish `1320` Match:**
  - **`+53 =2 -45` (`54.0%`, `~1,348` Elo)** @ `108.1 ms/move` (`-4.5 pp` vs `58.5%` 200g avg).
  - **Terminations:** `Win:checkmate=40`, `Win:adj=13`, `Draw:adj=2`, `Loss:checkmate=35`, `Loss:adj=10` (`0` repetitions/stalemates).
- **Conclusion:** Keep **`checkmate_priority`** (pure free wins) + standard **`is_repetition(3)`** clamp; `is_repetition(2)` veto at `0.85` + `mate_tiebreak` pushed the 0-ply model out of safe draws into `1-Ply Hang` losses.
