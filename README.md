# Underactuated Robotics Control: Acrobot and Pendubot

This repository demonstrates the application of modern Deep Reinforcement Learning (DRL) and Hybrid Optimal Control techniques to solve the swing-up and stabilization problems of classic underactuated robotic systems: the Acrobot and the Pendubot. 

These environments represent highly non-linear control challenges where the number of actuators is strictly less than the degrees of freedom. Achieving robust swing-up and absolute static equilibrium at the unstable top position requires precise integration of trajectory planning, learned dynamics, and state-feedback stabilization.

## Architecture and Implementations

### 1. Pendubot (Hybrid CEM Planner + LQR)
File: `pendubot_hybrid_cem.py`

The Pendubot has an actuated inner link and a completely passive outer link. This implementation leverages a hybrid control architecture combining learned predictive models with classical control theory:
- **Learned Structured Dynamics:** Instead of a pure black-box neural network, the system learns the foundational physical matrices (Mass, Coriolis, Gravity) via PyTorch to simulate the forward dynamics.
- **Cross-Entropy Method (CEM) for MPC:** During the swing-up phase, a CEM-based Model Predictive Controller evaluates 1500 candidate trajectories to pump kinetic energy into the passive link.
- **Linear Quadratic Regulator (LQR) Override:** Once the pendulum reaches the top unstable equilibrium (`cos(theta) > 0.95`), the system transitions to an LQR controller. The LQR gains are computed via the continuous algebraic Riccati equation for the linearized system dynamics to guarantee asymptotic stability.
- **Signal Filtering:** A Low-Pass Filter is applied to the LQR torque output to eliminate high-frequency chatter and discrete-time limit cycles, ensuring perfectly rigid balancing. Disturbance rejection allows the system to recover seamlessly from applied external impulses.

### 2. Acrobot (PPO with Reward Shaping)
File: `acrobot_ppo.py`

The Acrobot has a passive inner link and an actuated outer joint. 
- **Proximal Policy Optimization (PPO):** Utilizes the Stable Baselines3 implementation of PPO.
- **Custom Reward Wrapper:** The native sparse reward is overridden with an exponentially scaled Potential Energy reward function (`exp(tip_y)`). This explicitly encourages the policy to maximize height and penalizes joint velocity strictly at the apex to force zero-velocity stabilization.

## Installation

Install the required dependencies via pip:

```bash
pip install -r requirements.txt
```

## Usage

To evaluate the Acrobot PPO policy:
```bash
python acrobot_ppo.py
```

To evaluate the Pendubot Hybrid Controller (with disturbance rejection):
```bash
python pendubot_hybrid_cem.py
```
*Note: During the Pendubot visual simulation, once the robot reaches the top equilibrium, use the LEFT and RIGHT arrow keys to apply physical disturbances and observe the LQR controller's recovery.*
