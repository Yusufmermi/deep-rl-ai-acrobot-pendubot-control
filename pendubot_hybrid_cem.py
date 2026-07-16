import sys
import os
print(">>> PENDUBOT: HYBRID CEM AND DISTURBANCE TEST <<<")

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pygame

# --- 1. PENDUBOT ENVIRONMENT ---
class PendubotEnv(gym.Env):
    def __init__(self, render_mode=None):
        super(PendubotEnv, self).__init__()
        self.render_mode = render_mode
        self.action_space = spaces.Box(low=-20.0, high=20.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)
        
        self.dt = 0.02
        self.state = None
        self.screen_width = 600
        self.screen_height = 600
        self.screen = None
        self.clock = None
        self.step_count = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Always start from the bottom for swing-up tests
        self.state = np.array([np.pi, np.pi, 0.0, 0.0], dtype=np.float32) + np.random.uniform(-0.05, 0.05, 4)
        self.step_count = 0
        return self._get_obs(), {}

    def _get_obs(self):
        q1, q2, v1, v2 = self.state
        return np.array([np.cos(q1), np.sin(q1), np.cos(q2), np.sin(q2), v1, v2], dtype=np.float32)

    def step(self, action):
        u = action[0]
        q1, q2, v1, v2 = self.state

        m1, m2 = 0.5, 0.5
        l1, l2 = 0.5, 0.5
        g = 9.81

        M11 = (m1 / 3.0 + m2) * l1**2
        M22 = (m2 / 3.0) * l2**2
        M12 = 0.5 * m2 * l1 * l2 * np.cos(q1 - q2)
        M = np.array([[M11, M12], [M12, M22]])

        C1 = 0.5 * m2 * l1 * l2 * np.sin(q1 - q2) * v2**2
        C2 = -0.5 * m2 * l1 * l2 * np.sin(q1 - q2) * v1**2

        G1 = -(0.5 * m1 + m2) * g * l1 * np.sin(q1)
        G2 = -0.5 * m2 * g * l2 * np.sin(q2)

        b1, b2 = 0.05, 0.05 
        tau1 = u - b1 * v1 + b2 * (v2 - v1)
        tau2 = -b2 * (v2 - v1)
        Tau = np.array([tau1, tau2])

        RHS = Tau - np.array([C1, C2]) - np.array([G1, G2])
        acc = np.linalg.solve(M, RHS)

        v1 = np.clip(v1 + acc[0] * self.dt, -20.0, 20.0)
        v2 = np.clip(v2 + acc[1] * self.dt, -20.0, 20.0)
        q1 += v1 * self.dt
        q2 += v2 * self.dt

        q1 = (q1 + np.pi) % (2 * np.pi) - np.pi
        q2 = (q2 + np.pi) % (2 * np.pi) - np.pi

        self.state = np.array([q1, q2, v1, v2], dtype=np.float32)
        self.step_count += 1
        
        truncated = self.step_count >= 1500 
        
        if self.render_mode == "human":
            self.render()
            
        return self._get_obs(), 0.0, False, truncated, {}

    def render(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
            pygame.display.set_caption("Pendubot - Hybrid MPC Controller")
            self.clock = pygame.time.Clock()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        self.screen.fill((255, 255, 255))
        center = (self.screen_width // 2, self.screen_height // 2)
        q1, q2, _, _ = self.state
        
        x1 = int(center[0] + 120 * np.sin(q1))
        y1 = int(center[1] - 120 * np.cos(q1))
        x2 = int(x1 + 120 * np.sin(q2))
        y2 = int(y1 - 120 * np.cos(q2))

        pygame.draw.line(self.screen, (100, 100, 100), center, (x1, y1), 8) 
        pygame.draw.line(self.screen, (255, 0, 0), (x1, y1), (x2, y2), 8)   
        pygame.draw.circle(self.screen, (0, 0, 255), center, 12) 
        pygame.draw.circle(self.screen, (0, 0, 0), (x1, y1), 6)
        
        pygame.display.flip()
        self.clock.tick(60)

# --- 2. STRUCTURED DYNAMICS MODEL ---
class StructuredDynamicsModel(nn.Module):
    def __init__(self, dt=0.02):
        super(StructuredDynamicsModel, self).__init__()
        self.dt = dt
        self.M_net = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 3))
        self.C_net = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))
        self.G_net = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))

    def get_M_matrix(self, q):
        params = self.M_net(q)
        l11, l21, l22 = params[:, 0], params[:, 1], params[:, 2]
        batch_size = q.shape[0]
        L = torch.zeros((batch_size, 2, 2), device=q.device)
        L[:, 0, 0] = nn.functional.softplus(l11) + 1e-5
        L[:, 1, 0] = l21
        L[:, 1, 1] = nn.functional.softplus(l22) + 1e-5
        return torch.bmm(L, L.transpose(1, 2))

    def forward(self, state, action):
        q, v = state[:, 0:2], state[:, 2:4]
        M = self.get_M_matrix(q)
        C_vec, G_vec = self.C_net(state), self.G_net(q)
        
        tau = torch.zeros((state.shape[0], 2), device=state.device)
        tau[:, 0] = action[:, 0] 
        
        rhs = (tau - C_vec - G_vec).unsqueeze(-1) 
        q_ddot = torch.linalg.solve(M, rhs).squeeze(-1)
        
        next_v = torch.clamp(v + q_ddot * self.dt, -20.0, 20.0)
        next_q = q + next_v * self.dt
        next_q = (next_q + torch.pi) % (2 * torch.pi) - torch.pi
        
        return torch.cat([next_q, next_v], dim=1)

# --- 3. HYBRID CEM PLANNER ---
def get_mpc_action(model, state, device, horizon=40, num_samples=1500, cem_iters=3):
    model.eval()
    repeat_val = 4
    
    # Check current physical configuration
    q1_curr, q2_curr = state[0], state[1]
    
    # Enable Fine Stabilization mode if near the top equilibrium
    is_near_top = np.cos(q1_curr) > 0.95 and np.cos(q2_curr) > 0.95
    
    if is_near_top:
        # Fine stabilization mode: Narrow horizon and reduce sampling variance
        curr_horizon = 20
        sigma_start = 0.5 
    else:
        # Swing-up mode: Broad horizon and maximum variance
        curr_horizon = horizon
        sigma_start = 10.0
        
    action_steps = curr_horizon // repeat_val
    
    mu = torch.zeros(action_steps, 1, device=device)
    sigma = torch.ones(action_steps, 1, device=device) * sigma_start 
    
    with torch.no_grad():
        state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
        
        for i in range(cem_iters):
            if i == 0:
                if is_near_top:
                    base_actions = torch.empty(num_samples, action_steps, 1, device=device).uniform_(-5.0, 5.0)
                else:
                    base_actions = torch.empty(num_samples, action_steps, 1, device=device).uniform_(-20.0, 20.0)
            else:
                base_actions = mu + sigma * torch.randn(num_samples, action_steps, 1, device=device)
                base_actions = torch.clamp(base_actions, -20.0, 20.0)
                
            action_seq = base_actions.repeat_interleave(repeat_val, dim=1)
            total_rewards = torch.zeros(num_samples, device=device)
            curr_states = state_t.repeat(num_samples, 1)
            
            for t in range(curr_horizon):
                acts = action_seq[:, t, :]
                next_states = model(curr_states, acts)
                q1, q2, v1, v2 = next_states[:, 0], next_states[:, 1], next_states[:, 2], next_states[:, 3]
                
                dist1 = 1.0 - torch.cos(q1)
                dist2 = 1.0 - torch.cos(q2)
                
                # Height of the end effector
                tip_y = -torch.cos(q1) - torch.cos(q1 + q2)
                
                # Exponential reward for reaching the top + distance penalty
                height_reward = torch.exp(tip_y) * 10.0
                distance_cost = (dist1 * 20.0) + (dist2 * 50.0)
                
                # Control effort and velocity penalties
                vel_cost = 0.2 * (v1**2 + v2**2)
                effort_cost = 0.1 * (acts[:, 0]**2)
                
                # Strong incentives and penalties for perfect balance
                is_balanced = (dist1 < 0.05) & (dist2 < 0.05)
                balance_bonus = is_balanced.float() * 500.0
                vibrate_penalty = is_balanced.float() * (v1**2 + v2**2) * 2.0
                
                rewards = height_reward - (distance_cost + vel_cost + effort_cost) + balance_bonus - vibrate_penalty
                total_rewards += rewards
                curr_states = next_states
            
            elite_idx = torch.topk(total_rewards, k=int(num_samples * 0.1)).indices
            elite_actions = base_actions[elite_idx]
            
            mu = elite_actions.mean(dim=0)
            sigma = elite_actions.std(dim=0) + 0.05 
            
        best_idx = torch.argmax(total_rewards)
        return action_seq[best_idx, 0, :].cpu().numpy()

# --- 4. MAIN EXECUTION ---
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Device: {device}")

    env = PendubotEnv()
    model = StructuredDynamicsModel().to(device)
    
    MODEL_FILE = "pendubot_dynamics_model.pth"
    if os.path.exists(MODEL_FILE):
        print(f"\n[+] RECORD FOUND: Loading '{MODEL_FILE}'...")
        model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
    else:
        print("\n[-] No pretrained model found. Starting training from scratch...")
        print("\nPhase 1: Data Collection (Uniform State Exploration)...")
        data_steps = 100000 
        states, actions, next_states = [], [], []
        env.reset()
        curr_s = env.state.copy()
        
        for i in range(data_steps):
            if i % 500 == 0:
                env.state = np.random.uniform(-np.pi, np.pi, 4).astype(np.float32)
                env.state[2:] = np.random.uniform(-10.0, 10.0, 2) 
                curr_s = env.state.copy()

            act = env.action_space.sample()
            _, _, _, truncated, _ = env.step(act)
            next_s = env.state.copy()
            
            states.append(curr_s)
            actions.append(act)
            next_states.append(next_s)
            curr_s = next_s

        print(f"Phase 2: Training Structured Dynamics Model...")
        dataset = TensorDataset(torch.FloatTensor(np.array(states)).to(device), 
                                torch.FloatTensor(np.array(actions)).to(device), 
                                torch.FloatTensor(np.array(next_states)).to(device))
        dataloader = DataLoader(dataset, batch_size=256, shuffle=True)
        
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        epochs = 160 
        print("\n" + "="*40)
        print(f"{'EPOCH':<10} | {'AVERAGE LOSS':<20}")
        print("="*40)
        
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for b_states, b_actions, b_next_states in dataloader:
                optimizer.zero_grad()
                pred_next = model(b_states, b_actions)
                loss = criterion(pred_next[:, 2:4], b_next_states[:, 2:4])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()
                
            if (epoch + 1) % 5 == 0:
                print(f"{epoch+1:<10} | {total_loss/len(dataloader):.6f}")

        print("="*40)
        torch.save(model.state_dict(), MODEL_FILE)
        print(f"\n[+] TRAINING COMPLETED! Saved as '{MODEL_FILE}'")

    print("\nPhase 3: Visual Testing and Control Evaluation.")
    print(">>> NOTE: When the robot stabilizes at the top, you can apply disturbances using LEFT/RIGHT ARROW KEYS! <<<")
    
    test_env = PendubotEnv(render_mode="human")
    test_env.reset()
    test_env.render() # Initialize pygame before main loop
    
    prev_u_lqr = 0.0 # Low-pass filter memory
    while True:
        q1_curr, q2_curr = test_env.state[0], test_env.state[1]
        
        # Override with exact LQR logic if very close to the unstable equilibrium
        if np.cos(q1_curr) > 0.95 and np.cos(q2_curr) > 0.95:
            # LQR loop must run at 50Hz (every physics step)
            for _ in range(4):
                q1, q2, v1, v2 = test_env.state
                q1_err = (q1 + np.pi) % (2 * np.pi) - np.pi
                q2_err = (q2 + np.pi) % (2 * np.pi) - np.pi
                
                # Soft LQR Gains optimized to prevent limit cycle vibration
                K = np.array([-6.976, -71.928, -11.584, -11.811])
                u_raw = - (K[0]*q1_err + K[1]*q2_err + K[2]*v1 + K[3]*v2)
                
                # Signal smoothing via Low-Pass Filter to eliminate high-frequency chatter
                u_lqr = 0.7 * prev_u_lqr + 0.3 * u_raw
                prev_u_lqr = u_lqr
                
                best_action = np.array([u_lqr], dtype=np.float32)
                best_action = np.clip(best_action, -20.0, 20.0)
                
                pygame.event.pump()
                keys = pygame.key.get_pressed()
                if keys[pygame.K_LEFT]: test_env.state[2] -= 8.0
                if keys[pygame.K_RIGHT]: test_env.state[2] += 8.0
                
                _, _, _, truncated, _ = test_env.step(best_action)
                if truncated:
                    break
        else:
            prev_u_lqr = 0.0 # Reset LQR memory when disengaged
            best_action = get_mpc_action(model, test_env.state, device, num_samples=500, cem_iters=2)
            
            # --- DISTURBANCE HANDLING ---
            pygame.event.pump()
            keys = pygame.key.get_pressed()
            if keys[pygame.K_LEFT]:
                test_env.state[2] -= 8.0  # Left disturbance kick
                print(">>> Left Disturbance Applied!")
            if keys[pygame.K_RIGHT]:
                test_env.state[2] += 8.0  # Right disturbance kick
                print(">>> Right Disturbance Applied!")
            # ------------------------------------------

            for _ in range(4):
                _, _, _, truncated, _ = test_env.step(best_action)
                if truncated:
                    break
                
        if truncated:
            print("Episode finished. Resetting environment...")
            test_env.reset()