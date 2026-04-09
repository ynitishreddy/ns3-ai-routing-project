"""
experiments/run_rl_sim.py
--------------------------
Connects to the running NS-3 simulation via ns3-gym,
feeds observations into the trained RL agent, and returns
next-hop actions back to NS-3.

Run AFTER starting the NS-3 simulation in RL mode:
  Terminal 1:  ./ns3 run "rl_routing_sim --mode=rl --simTime=60"
  Terminal 2:  python experiments/run_rl_sim.py

The script saves per-step logs to results/rl_agent_log.csv
"""

import os
import csv
import torch
import numpy as np
import gym
import ns3gym  # noqa: F401  — registers the ns3 gym environment

from models.dqn          import DQN
from models.lstm_routing_model import LSTMModel
from models.state_encoder      import StateEncoder

# ------------------------------------------------------------------ #
#  CONFIG
# ------------------------------------------------------------------ #
TRAINED_MODEL_PATH = "models/routing_agent_trained.pt"
LSTM_MODEL_PATH    = "models/lstm_routing_model.pt"

HIDDEN_SIZE       = 64
LSTM_INPUT_SIZE   = 8
STATE_SIZE        = HIDDEN_SIZE + 1
ACTION_SIZE       = 5

NS3_PORT          = 5555
MAX_STEPS         = 60          # safety cap
RESULTS_DIR       = "results"
# ------------------------------------------------------------------ #

os.makedirs(RESULTS_DIR, exist_ok=True)


def build_state(obs, state_encoder, lstm_model):
    """
    obs: list/array [queue_length, packet_rate, delay]
    Returns combined_state tensor [1, STATE_SIZE]
    """
    obs_tensor = torch.tensor(obs, dtype=torch.float32)        # [3]
    obs_tensor = obs_tensor.unsqueeze(0).unsqueeze(0)          # [1, 1, 3]

    with torch.no_grad():
        state_enc = state_encoder(obs_tensor)                  # [1, hidden_size]

        lstm_input = torch.zeros(1, 1, LSTM_INPUT_SIZE)
        lstm_input[:, :, :3] = obs_tensor
        traffic_pred = lstm_model(lstm_input).view(1, 1)       # [1, 1]

    combined = torch.cat([state_enc, traffic_pred], dim=-1)    # [1, STATE_SIZE]
    return combined


def main():
    # ---- Load models -------------------------------------------- #
    print("Loading trained DQN agent...")
    dqn = DQN(state_size=STATE_SIZE, action_size=ACTION_SIZE)
    dqn.load_state_dict(
        torch.load(TRAINED_MODEL_PATH, weights_only=True)
    )
    dqn.eval()

    print("Loading LSTM model...")
    lstm_model = LSTMModel(input_size=LSTM_INPUT_SIZE, hidden_size=HIDDEN_SIZE)
    lstm_model.load_state_dict(
        torch.load(LSTM_MODEL_PATH, weights_only=True)
    )
    lstm_model.eval()

    state_encoder = StateEncoder(input_size=3, hidden_size=HIDDEN_SIZE)

    # ---- Connect to NS-3 via ns3-gym ----------------------------- #
    print(f"Connecting to NS-3 on port {NS3_PORT}...")
    from ns3gym import ns3env
    env = ns3env.Ns3Env(port=NS3_PORT, startSim=False)
    obs = env.reset()
    print(f"Connected! Initial obs: {obs}")

    # ---- Logging ------------------------------------------------- #
    log_path = os.path.join(RESULTS_DIR, "rl_agent_log.csv")
    log_file = open(log_path, "w", newline="")
    writer   = csv.writer(log_file)
    writer.writerow(["step", "queue_length", "packet_rate", "delay",
                     "action", "reward", "done"])

    # ---- Step loop ----------------------------------------------- #
    total_reward = 0.0
    step         = 0

    print("\nRL agent running...\n")

    while True:
        # Build combined state from raw observation
        combined_state = build_state(obs, state_encoder, lstm_model)

        # Greedy action (no exploration during deployment)
        with torch.no_grad():
            q_vals = dqn(combined_state)[0]
            action = torch.argmax(q_vals).item()

        # Send action to NS-3, receive next observation
        obs, reward, done, info = env.step(action)

        total_reward += reward
        step         += 1

        writer.writerow([
            step,
            obs[0], obs[1], obs[2],
            action, reward, done
        ])

        print(f"  Step {step:>4} | "
              f"obs=[{obs[0]:.2f}, {obs[1]:.2f}, {obs[2]:.2f}] | "
              f"action={action} | reward={reward:.3f} | "
              f"total={total_reward:.2f}")

        if done or step >= MAX_STEPS:
            print(f"\nSimulation ended at step {step}. "
                  f"Total reward: {total_reward:.2f}")
            break

    log_file.close()
    env.close()
    print(f"Agent log saved → {log_path}")


if __name__ == "__main__":
    main()
