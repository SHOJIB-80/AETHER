from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
MODEL = ROOT / "models" / "best" / "best_model.zip"

st.set_page_config(page_title="AETHER | Autonomous Landing Lab", page_icon="🚀", layout="wide")

st.markdown("""
<style>
.stApp {background: radial-gradient(circle at 80% 0%, #172554 0%, #090f1d 38%, #070b13 100%); color:#e8eef9;}
.block-container {padding-top:2rem; max-width:1450px;}
[data-testid="stMetric"] {background:rgba(20,31,52,.78); border:1px solid #263852; padding:18px; border-radius:14px;}
.hero {padding:28px 30px; border:1px solid #263852; border-radius:20px; background:linear-gradient(120deg,rgba(17,31,54,.96),rgba(12,20,35,.78));}
.kicker {color:#67e8f9; letter-spacing:.18em; font-size:.75rem; font-weight:700;}
.hero h1 {font-size:3rem; margin:.3rem 0; color:#f4f7ff;}
.hero p {color:#aebbd0; font-size:1.05rem; max-width:850px;}
.section {color:#dce8fb; font-weight:700; font-size:1.2rem; margin-top:1rem;}
.small {color:#91a3bd; font-size:.88rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="kicker">AUTONOMOUS SYSTEMS / REINFORCEMENT LEARNING</div>
  <h1> AETHER <span style="color:#67e8f9">/</span> Landing Intelligence</h1>
  <p>An experimental autonomous landing agent trained with Proximal Policy Optimization (PPO).
  Track training, evaluate landing behavior, and compare measurable outcomes.</p>
</div>
""", unsafe_allow_html=True)

st.write("")

# --- file selector: prefer v4 evaluator files, fall back to legacy CSVs ---
csv_files = sorted(RESULTS_DIR.glob("*.csv")) if RESULTS_DIR.exists() else []
v4_files = [p for p in csv_files if p.name.startswith("eval_")]
legacy_files = [p for p in csv_files if not p.name.startswith("eval_")]
ordered = v4_files + legacy_files

selected = None
df = pd.DataFrame()
is_v4 = False
if ordered:
    labels = [p.name for p in ordered]
    choice = st.selectbox(
        "Evaluation file",
        labels,
        index=0,
        help="v4 files (eval_*.csv, from src.evaluate v4) show physical outcomes and precision metrics. "
             "Legacy files (evaluation*.csv) use older, superseded definitions.",
    )
    selected = ordered[labels.index(choice)]
    try:
        df = pd.read_csv(selected)
    except Exception as exc:  # pragma: no cover
        st.error(f"Could not read {selected.name}: {exc}")
        df = pd.DataFrame()
    is_v4 = selected.name.startswith("eval_")
else:
    st.info("No evaluation CSVs found in results/. Run: python -m src.evaluate --episodes 50")

if selected is not None:
    st.caption(f"Showing: `{selected.name}`" + ("" if is_v4 else " — legacy format, superseded definitions"))

c1, c2, c3, c4 = st.columns(4)
if not df.empty and "reward" in df.columns:
    c1.metric("Evaluation episodes", f"{len(df)}")
    c2.metric("Mean episode reward", f"{df['reward'].mean():.1f}")
    c3.metric("Best episode reward", f"{df['reward'].max():.1f}")
    c4.metric("Model available", "YES" if MODEL.exists() else "NO")
else:
    c1.metric("Evaluation episodes", "—")
    c2.metric("Mean episode reward", "—")
    c3.metric("Best episode reward", "—")
    c4.metric("Model available", "YES" if MODEL.exists() else "NOT YET")

# --- v4: separate outcome vs precision metrics ---
if is_v4 and not df.empty and "env_outcome" in df.columns:
    st.markdown('<div class="section">Physical outcome vs precision success (evaluator v4)</div>', unsafe_allow_html=True)
    st.caption(
        "Environment outcome (crash / out-of-bounds / timeout / settled) is reported separately from "
        "precision success (settled, both legs on the pad, gentle first touchdown, upright). "
        "Touchdown thresholds are provisional: |vx| ≤ 0.30, |vy| ≤ 0.30, |angle| ≤ 0.20 rad."
    )
    oc1, oc2, oc3, oc4 = st.columns(4)
    n = len(df)
    settled = int((df["env_outcome"] == "SETTLED").sum()) if "env_outcome" in df else 0
    crashed = int((df["env_outcome"] == "CRASH").sum()) if "env_outcome" in df else 0
    oob = int((df["env_outcome"] == "OUT_OF_BOUNDS").sum()) if "env_outcome" in df else 0
    if "precision_success" in df.columns:
        prec = df["precision_success"].astype(str).str.lower().isin(["true", "1", "1.0"])
        n_prec = int(prec.sum())
    else:
        n_prec = 0
    oc1.metric("Settled (env outcome)", f"{settled}/{n} ({settled/n*100:.0f}%)")
    oc2.metric("Precision successes", f"{n_prec}/{n} ({n_prec/n*100:.0f}%)")
    oc3.metric("Crashes", f"{crashed}/{n}")
    oc4.metric("Out of bounds", f"{oob}/{n}")

    left, right = st.columns([1.5, 1])
    with left:
        if "reward" in df.columns and "episode" in df.columns:
            st.line_chart(df[["episode", "reward"]].set_index("episode"), height=300)
    with right:
        st.markdown('<div class="section">Outcome breakdown</div>', unsafe_allow_html=True)
        if "status" in df.columns:
            st.dataframe(df["status"].value_counts().rename("episodes").to_frame(), width="stretch")
        if "touchdown_quality" in df.columns:
            st.markdown('<div class="section">First-touchdown quality</div>', unsafe_allow_html=True)
            st.dataframe(df["touchdown_quality"].value_counts().rename("episodes").to_frame(), width="stretch")
            st.caption("First contact of either leg, pre-step velocity (50 Hz approximation).")
        if "duration_sec" in df.columns:
            st.caption(
                f"Mean duration: {df['duration_sec'].mean():.1f}s overall"
                + (f" · {df.loc[prec, 'duration_sec'].mean():.1f}s among precision successes"
                   if n_prec and "duration_sec" in df else "")
            )
        if "weighted_engine_proxy" in df.columns:
            st.caption(
                "Engine proxy is a declared weighted count (0.30/main step + 0.03/side step), "
                "not measured fuel — this simulator has no fuel tank."
            )

left, right = st.columns([1.5, 1])
with left:
    st.markdown('<div class="section">Performance overview</div>', unsafe_allow_html=True)
    if not df.empty and "reward" in df.columns and "episode" in df.columns:
        chart_df = df[["episode", "reward"]].set_index("episode")
        st.line_chart(chart_df, height=300)
    elif not df.empty:
        st.info("This file has no episode/reward columns to chart.")
    else:
        st.info("No evaluation results yet. Train the agent, then run the evaluation command to populate this dashboard.")

with right:
    st.markdown('<div class="section">Experiment status</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background:rgba(20,31,52,.65);border:1px solid #263852;border-radius:14px;padding:18px;">
      <p><span style="color:#67e8f9">●</span> Environment: LunarLander-v3</p>
      <p><span style="color:#67e8f9">●</span> Algorithm: PPO</p>
      <p><span style="color:#67e8f9">●</span> Policy: MlpPolicy</p>
      <p><span style="color:#67e8f9">●</span> Model file: {"Found" if MODEL.exists() else "Not trained yet"}</p>
      <p class="small">This dashboard reports measured results only after evaluation has been run.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="section">Evaluation data</div>', unsafe_allow_html=True)
if not df.empty:
    st.dataframe(df, width="stretch", hide_index=True)
else:
    st.caption("Evaluation table will appear here after the first evaluation run.")

st.markdown("---")
st.markdown("**AETHER** · Portfolio research project · Built with Gymnasium, Stable-Baselines3 and Streamlit")
st.caption("Important: a rising training reward is not proof of reliable landing. Evaluate across multiple episodes and report success criteria transparently.")
