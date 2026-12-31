from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "evaluation.csv"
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
c1, c2, c3, c4 = st.columns(4)
df = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame()
if not df.empty:
    c1.metric("Evaluation episodes", f"{len(df)}")
    c2.metric("Mean episode reward", f"{df['reward'].mean():.1f}")
    c3.metric("Best episode reward", f"{df['reward'].max():.1f}")
    c4.metric("Model available", "YES" if MODEL.exists() else "NO")
else:
    c1.metric("Evaluation episodes", "—")
    c2.metric("Mean episode reward", "—")
    c3.metric("Best episode reward", "—")
    c4.metric("Model available", "YES" if MODEL.exists() else "NOT YET")

left, right = st.columns([1.5, 1])
with left:
    st.markdown('<div class="section">Performance overview</div>', unsafe_allow_html=True)
    if not df.empty:
        chart_df = df[["episode", "reward"]].set_index("episode")
        st.line_chart(chart_df, height=300)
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
