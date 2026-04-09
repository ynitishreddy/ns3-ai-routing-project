import random
import torch
from tqdm import tqdm
from models.state_encoder import StateEncoder
from models.lstm_routing_model import LSTMModel
from rl_agent.routing_agent import RoutingAgent
from utils_new.data_preprocessing import load_rl_dataset

# ------------------------------------------------------------------ #
#  CONFIG — tweak these to balance speed vs quality
# ------------------------------------------------------------------ #
MAX_ROWS         = 2000   # cap dataset rows (2k rows ~ 5-10 min total on CPU)
EPISODES         = 10     # 10 episodes is enough to see the agent learning
TRAIN_EVERY      = 8      # train once every 8 steps (less overhead)
MIN_MEMORY       = 64     # wait until 64 transitions before training starts
BATCH_SIZE       = 32
HIDDEN_SIZE      = 64
LSTM_INPUT_SIZE  = 8      # must match your saved lstm_routing_model.pt
ACTION_SIZE      = 5
# ------------------------------------------------------------------ #


def compute_reward(next_step):
    """
    Reward: maximize packet_rate, minimize queue_length and delay.
    next_step: tensor of shape [features]
    """
    queue_length = next_step[0].item()
    packet_rate  = next_step[1].item()
    delay        = next_step[2].item()
    return packet_rate - delay - queue_length


def main():

    # ------------------------------------------------------------------ #
    # 1.  Load & slice dataset
    # ------------------------------------------------------------------ #
    print("Loading dataset...")
    dataset = load_rl_dataset("network_dataset_rl.csv")   # [num_steps, 3]
    total_rows = dataset.shape[0]
    print(f"  Full dataset : {total_rows} rows")

    # Cap to MAX_ROWS so training finishes quickly
    if total_rows > MAX_ROWS:
        dataset = dataset[:MAX_ROWS]
        print(f"  Trimmed to   : {MAX_ROWS} rows  (raise MAX_ROWS to use more data)")

    dataset = dataset.unsqueeze(1)   # [MAX_ROWS, seq_len=1, features=3]

    # ------------------------------------------------------------------ #
    # 2.  Build & load models
    # ------------------------------------------------------------------ #
    print("Loading models...")
    lstm_model = LSTMModel(input_size=LSTM_INPUT_SIZE, hidden_size=HIDDEN_SIZE)
    lstm_model.load_state_dict(
        torch.load("models/lstm_routing_model.pt", weights_only=True)
    )
    lstm_model.eval()

    state_encoder = StateEncoder(input_size=3, hidden_size=HIDDEN_SIZE)
    state_size    = HIDDEN_SIZE + 1   # encoder output + 1 traffic prediction scalar
    agent         = RoutingAgent(state_size=state_size, action_size=ACTION_SIZE)

    # ------------------------------------------------------------------ #
    # 3.  Pre-compute ALL states ONCE
    #     Biggest speedup — LSTM + StateEncoder run once per row instead
    #     of once per row per episode (saves ~10x time on CPU)
    # ------------------------------------------------------------------ #
    print("Pre-computing states (runs once, reused every episode)...")
    all_states = []
    with torch.no_grad():
        for i in tqdm(range(len(dataset)), unit="row", leave=False):
            state_enc  = state_encoder(dataset[i:i+1])          # [1, hidden_size]

            lstm_input = torch.zeros(1, 1, LSTM_INPUT_SIZE)
            lstm_input[:, :, :3] = dataset[i:i+1]
            traffic_pred = lstm_model(lstm_input).view(1, 1)    # [1, 1]

            combined = torch.cat([state_enc, traffic_pred], dim=-1)  # [1, state_size]
            all_states.append(combined.detach())

    print(f"  Done. {len(all_states)} states cached.\n")

    # ------------------------------------------------------------------ #
    # 4.  Training loop
    # ------------------------------------------------------------------ #
    step_counter = 0

    for episode in range(EPISODES):
        episode_reward = 0.0
        train_count    = 0

        pbar = tqdm(
            range(len(dataset) - 1),
            desc=f"Ep {episode + 1:>2}/{EPISODES}",
            unit="step",
            leave=False,
        )

        for i in pbar:
            combined_state      = all_states[i]        # reuse pre-computed state
            combined_next_state = all_states[i + 1]

            action = agent.select_action(combined_state)
            reward = compute_reward(dataset[i + 1, 0])
            done   = (i == len(dataset) - 2)

            agent.store((combined_state, action, reward, combined_next_state, done))
            episode_reward += reward

            step_counter += 1
            if step_counter % TRAIN_EVERY == 0 and len(agent.memory) >= MIN_MEMORY:
                batch = random.sample(agent.memory, BATCH_SIZE)
                agent.train(batch)
                train_count += 1

            pbar.set_postfix(
                rew=f"{reward:.2f}",
                eps=f"{agent.epsilon:.3f}",
                mem=len(agent.memory),
                tr=train_count,
            )

        pbar.close()
        print(
            f"Episode {episode + 1:>2}/{EPISODES} | "
            f"Total reward: {episode_reward:>8.2f} | "
            f"Epsilon: {agent.epsilon:.4f} | "
            f"Memory: {len(agent.memory):>5} | "
            f"Trains: {train_count}"
        )

    # ------------------------------------------------------------------ #
    # 5.  Save trained agent
    # ------------------------------------------------------------------ #
    torch.save(agent.model.state_dict(), "models/routing_agent_trained.pt")
    print("\nTraining complete. Model saved → models/routing_agent_trained.pt")


if __name__ == "__main__":
    main()
