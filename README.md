# Autonomous Valet Parking Agent (Reinforcement Learning)

**Course:** BMDS2114 Machine Learning (Semester 202609)  
**Programme:** Bachelor in Data Science (RDSY2S2) — Tutorial Group G4  
**Tutor:** Assoc. Prof. Dr. Goh Chin Pang  
## Live Interactive Prototype
- **Streamlit Web App:** [Launch Interactive Parking RL Demo]([https://你的链接.streamlit.app](https://autonomous-parking-rl-prototype-jfp2ogtwbqwa4nbmp2ynxb.streamlit.app/))
  
## Team Members
| No. | Name | Student ID | Role |
| :--- | :--- | :--- | :--- |
| 1 | Teo Hong Yu | 26WMR12548 | Project Lead, MDP Environment Architecture & System Integration |
| 2 | Ko Yi Chao | 26WMR12497 | Static Multi-Paradigm RL Algorithms & Sample-Efficiency Analysis |
| 3 | Teh Kok Yao | 26WMR12545 | Dynamic Pedestrian Avoidance & Function Approximation (Double DQN) |
| 4 | Teong Kai Zhe | 26WMRxxxxx | Interactive Streamlit Prototype, Visualization & Report Compilation |

---

## Project Overview
This project investigates a two-stage Reinforcement Learning (RL) autonomous parking framework under steering slip, sensor localization dropout, non-stationary bay shifts, and dynamic moving pedestrians across four distinct parking lot topologies (`Primary 8x8 Lot`, `Risky Shortcut vs Safe Detour`, `Multi-Aisle Maze`, and `Narrow Corridor`):

1. **Static Multi-Paradigm Benchmarking & Robustness (Part A & Part B.1–B.3):**
   - Compares **Dynamic Programming (Value Iteration)**, **First-Visit Monte Carlo**, **On-Policy SARSA**, **Off-Policy Q-Learning**, and **Stochastic Dyna-Q (`n=10`)** across 1,000 shared-seed episodes under 10% perpendicular steering slip.
   - Incorporates automated random hyperparameter search, **Dead-Reckoning sensor-dropout imputation**, **5-Fold Multi-Seed Bagged Hybrid Ensembles**, and **oracle-free Drift-Aware Online RL** for unexpected bay occupation recovery.
2. **Dynamic Pedestrian Avoidance & Deep Function Approximation (Extension 2):**
   - Extends the MDP with two free-roaming 2D pedestrians and an explicit `WAIT/YIELD` action.
   - Overcomes tabular state-space explosion (5,100 full Markov states) via a **Compact Local Relative-State Tabular Q** controller and a **pure-NumPy 14-feature Multi-Map Double DQN** (`NumPy-MLP`, zero PyTorch/TensorFlow runtime dependencies).

---

## Directory Structure
```text
BMDS2114_G4_Autonomous_Valet_Parking_Code/
├── Autonomous_Parking_RL_Final.ipynb   # Complete experiment pipeline, training & evaluation notebook
├── app.py                              # Interactive Streamlit playback & Q-value explainability app
├── parking_demo_bundle.pkl             # Pre-trained multi-map static & dynamic model weights bundle
├── fig_static_paradigms.png            # Static 5-paradigm benchmark & sample efficiency summary figure
├── fig_dynamic_comparison.png          # Dynamic Wide-2D pedestrian avoidance benchmark figure
├── requirements.txt                    # Python package dependencies
└── README.md                           # Project documentation and setup instructions
