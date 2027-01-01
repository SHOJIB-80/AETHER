# AETHER — Repo Audit & Next Steps (1 Jan 2027)

Audited against `AETHER_PROJECT_HANDOVER.md`. Repo: https://github.com/SHOJIB-80/AETHER
Tested here on Linux with Gymnasium 1.2.2 / SB3 2.9.2. Your Windows machine reports
Gymnasium 1.4.0 — re-run the checks in §4 there before trusting numbers absolutely.

## 1. What the repo actually contains (verified, not reconstructed)

| Handover claim | Repo reality |
|---|---|
| Baseline `models/best/best_model.zip` is the critical v0.2 checkpoint | ✅ Present. SHA256 `f94a1580…4d4a`. `models/aether_v02_baseline.zip` is **bit-identical** (same hash) — backup confirmed good. |
| `models/aether_ppo_final.zip` original final | ✅ Present, different hash (`e98546e0…`). Also two extra 20k smoke models (`best_model_20k`, `aether_ppo_final_20k`). |
| v0.3 / v0.4 experiments | ✅ Source + models + logs present. v0.3 best is a *different* file from v0.3 final. |
| Evaluator v3 in `src/evaluate.py` | ✅ Confirmed. Overwrites `results/evaluation_v3.csv`, captures both-leg contact post-step, no pad/sleep/OOB checks. The flawed patch from the handover was **not** applied (no `left_contact` variables). |
| `app.py` reads `results/evaluation.csv` | ✅ Confirmed — stale vs newer CSVs. Fixed in this delivery. |
| `requirements.txt` unpinned, no lock file | ✅ Confirmed. No `requirements-lock.txt` in repo. |
| `.gitignore` ignores `logs/*`, `models/*`, `results/*` | ⚠️ Those dirs were force-uploaded anyway (files exist in git despite ignore rules). New v4 CSVs will also need `git add -f` or a `.gitignore` change. |
| `src/__pycache__/*.pyc` committed | ⚠️ Present in repo despite ignore rule. Harmless, but clean up later. |
| Handover file in repo | ❌ Not committed. Add `AETHER_PROJECT_HANDOVER.md` to repo root. |

Baseline training config in `src/train.py` matches the handover exactly
(PPO MlpPolicy, lr 3e-4, n_steps 2048, batch 64, epochs 10, γ 0.99, λ 0.95, clip 0.2,
EvalCallback every 10k × 10 episodes, seed 42). Monitor log shows ~500k steps
ran (50 eval points × 10k). Good.

## 2. Physics contract — verified from installed source

`LunarLander.step` termination (Gymnasium 1.2.2 source inspected here):

```python
if self.game_over or abs(state[0]) >= 1.0: terminated, reward = -100
if not self.lander.awake:                   terminated, reward = +100
```

- `game_over` = lander **body** touched terrain (contact listener). Leg contact does **not** set it.
- `abs(obs[0]) >= 1.0` = horizontal out-of-bounds. **Neither old evaluator checked this.**
- Sleeping body (`awake == False`) = normal successful env termination.
- Time limit 1000 steps → `truncated`.
- Pad: `helipad_x1=8, helipad_x2=12, helipad_y≈3.333`. Legs are separate bodies
  (`env.unwrapped.legs[0/1]`) whose x-positions can be measured directly.
- Reward reproduction check: new evaluator mean 162.39 vs old CSV 164.77 on seeds
  10000–10049 — close but not identical because this sandbox runs Gymnasium 1.2.2
  vs your 1.4.0. **Re-run on your machine for the official baseline numbers.**

## 3. New evaluator v4 — what changed and what it found

New files: `src/evaluate.py` (complete replacement, v4.0.0), `tests/test_evaluate.py`
(17 tests, all passing), updated `app.py` (file selector + separate outcome/precision panels).

Evaluator v4 records per episode: env outcome vs precision status (crash has priority
over settled), first either-leg contact (pre-step velocity as 50 Hz impact approximation,
post-step state, first two-leg contact separately), bounce count, final position/pad error
from **actual leg x-positions**, settled/awake state, duration, raw action counts
(idle+left+main+right = steps, asserted), declared engine proxy (0.30/main + 0.03/side —
**not fuel**), plus a `.metadata.json` sidecar (model SHA256, versions, thresholds, seeds).
Outputs are never overwritten silently. CLI: `--model --episodes --seed-start --output
--overwrite --render --trajectory --max-horizontal-speed --max-vertical-speed --max-angle`.

### Same-evaluator results (seeds 10000–10049, deterministic, 50 eps each)

| Model | Mean reward | CRASH | OUT_OF_BOUNDS | SETTLED | Precision (0.30/0.30/0.20) |
|---|---:|---:|---:|---:|---:|
| v0.2 baseline (`best_model`) | 162.39 | 11 | 0 | 39 | 0/50 |
| v0.3 best (20k, from scratch) | −334.91 | 25 | 25 | 0 | 0/50 |
| v0.4 final (20k, from scratch) | −1910.63 | 0 | 50 | 0 | 0/50 |

**Why baseline precision = 0/50 — read this before panicking.** I traced episode 1
step-by-step: first leg contact at step 363 with pre-step vy = −0.68, post-step −0.51.
The capture is correct. The baseline genuinely descends at ~0.8 sim-units/s at touchdown
(median over settled episodes), while horizontal median is 0.32 and angle is excellent
(median ≈0.00 rad). The inherited 0.30 vertical threshold was never calibrated against
this policy — **no episode in 50 meets it**, so it currently distinguishes nothing.
Also: only 13/39 settled episodes have *both legs* on the pad (median pad error 2.35
units among settled) — the old evaluators never measured this at all.

Honest baseline summary so far: **78% settles without crashing (39/50), 22% crashes,
but landings are fast and often off-pad.** The old "78% / 54% / 14%" figures were three
different definitions of three different things. Do not quote any of them as success rate.

## 4. What you must do on your Windows machine (in order)

Run from project root (`…\aether_rocket_landing_ai`), venv active:

```powershell
# 0. Replace files with the delivered versions: src\evaluate.py, app.py, tests\
# 1. Confirm your Gymnasium version + capture the lock file
python --version
python -c "import gymnasium, stable_baselines3; print(gymnasium.__version__, stable_baselines3.__version__)"
python -m pip freeze | Set-Content -Encoding utf8 requirements-lock.txt

# 2. Unit tests (no simulation needed)
python -m tests.test_evaluate

# 3. Official baseline benchmark (this overwrites nothing)
python -m src.evaluate --model models/best/best_model --episodes 50 --seed-start 10000 --output results/eval_v02_baseline_v4_10000_50eps.csv

# 4. Same-evaluator comparison for v0.3 / v0.4
python -m src.evaluate --model models/v03/best/best_model --episodes 50 --seed-start 10000 --output results/eval_v03_v4_10000_50eps.csv
python -m src.evaluate --model models/v04/aether_v04_final --episodes 50 --seed-start 10000 --output results/eval_v04_v4_10000_50eps.csv

# 5. Visual spot-check a few episodes, then dashboard
python -m src.play --model models/best/best_model --episodes 3
streamlit run app.py
```

If step 3 gives very different rewards than mean ≈165, your Gymnasium 1.4.0 physics
differs from 1.2.2 — send me the output and we will pin versions before fine-tuning.

**Commit note:** `git add -f` the new CSVs/metadata (`.gitignore` blocks `results/*`),
or edit `.gitignore` to allow `results/eval_*`. Also commit `requirements-lock.txt`,
`AETHER_PROJECT_HANDOVER.md`, and this audit. Never commit `.venv`.

## 5. Recommended next milestone (only after §4 passes)

1. **Agree thresholds with evidence, then freeze them.** Decide: is |vy|≤0.30 at first
   contact the real "gentle" target (meaning fine-tuning must roughly halve descent
   speed), or should the target be e.g. 0.5? Same for pad: both-legs-on-pad is strict
   but honest. Freeze before training; never tune to inflate the rate. Report the full
   distributions (already in CSVs) alongside any pass rate.
2. **Fine-tune, don't retrain from scratch.** `PPO.load("models/best/best_model")` in a
   wrapper env, lr 1e-5…5e-5, short runs (e.g. 50k), checkpoint every 10k into
   `models/v05/`, baseline untouched. Objective sketch: penalise excess downward speed
   near pad (desired vy grows with altitude), horizontal drift, tilt, hover time; small
   engine cost; terminal precision bonus. Log each component separately.
3. **Held-out seeds for final verdict.** Seeds 10000–10049 are now development seeds.
   Reserve e.g. 20000–20099 for final comparison; report Wilson CIs.
4. Later: mission-control UI with live playback/trajectory (current dashboard is results-only).

## 6. Limitations

- Sandbox numbers use Gymnasium 1.2.2, not your 1.4.0 — treat §3 table as provisional
  until §4 step 3 is run locally.
- First-contact velocity is a pre-step 50 Hz approximation, not exact impact velocity.
- Engine "proxy" is a weighted action count, not fuel mass or SI thrust.
- This is a simulated 2D lander, not a flight controller. No real-world landing claim.
