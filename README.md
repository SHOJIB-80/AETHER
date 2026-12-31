# AETHER — Autonomous Rocket Landing Intelligence

A portfolio-oriented reinforcement-learning project that trains and evaluates an autonomous lander in the Gymnasium LunarLander environment using PPO (Stable-Baselines3).

> **Research honesty:** the repository starts as a reproducible baseline. Do not claim a landing success rate or performance improvement until you have run evaluation and recorded the results.

## Project goals

- Train an agent with Proximal Policy Optimization (PPO).
- Evaluate behavior across multiple episodes and random seeds.
- Track reward trends and episode outcomes.
- Compare the baseline with later reward-shaping experiments.
- Present measured results through a Streamlit dashboard.

## Architecture

```text
Gymnasium LunarLander-v3
          |
     8 observations
          |
    PPO policy network
          |
   4 discrete actions
          |
  physics + reward signal
          |
    experience / updates
          |
      trained model
          |
   evaluation + dashboard
```

## Requirements

- Python 3.10 or newer (Python 3.11 recommended)
- A working desktop environment for the rendered simulation
- Internet access for the initial package installation

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `py -3.11` is unavailable, install Python 3.11 or use `python` to create the environment.

## 1. Verify the simulation

```powershell
python -m src.check_env
```

A LunarLander window should open. Close the window after checking that the simulation runs.

## 2. Train the baseline PPO agent

```powershell
python -m src.train --timesteps 500000
```

The best checkpoint is written under `models/best/`; the final checkpoint is written under `models/`. Training logs are written under `logs/`.

For a quick smoke test only:

```powershell
python -m src.train --timesteps 20000
```

A short smoke test is not a meaningful performance evaluation.

## 3. Evaluate the best checkpoint

```powershell
python -m src.evaluate --episodes 50
```

The results are saved to `results/evaluation.csv`.

## 4. Watch the trained agent

```powershell
python -m src.play --episodes 5
```

## 5. Launch the portfolio dashboard

```powershell
streamlit run app.py
```

The dashboard displays evaluation results after `src.evaluate` has generated the CSV.

## Important metrics to report

- Mean and median episode reward
- Reward standard deviation
- Landing success rate (define success explicitly)
- Crash / failure rate
- Episode length
- Performance across multiple random seeds

Do not use reward alone as a proxy for a safe landing. Inspect trajectories and define success criteria before comparing agents.

## Planned research upgrades

1. Add a clearly documented custom reward wrapper.
2. Compare baseline PPO against shaped-reward PPO using the same evaluation seeds.
3. Add landing-specific metrics and trajectory visualizations.
4. Test robustness across randomized initial conditions.
5. Add a reproducible experiment table and final results to this README.

## Current limitations

- This is a 2D benchmark environment, not a flight-certified rocket controller.
- LunarLander is a simplified lander task, not a physically faithful model of a real orbital rocket.
- The baseline does not yet implement custom fuel accounting or a custom landing reward.
- The dashboard visualizes evaluation data; it does not claim that training has already succeeded.

## License

Choose a license before publishing the repository publicly.
