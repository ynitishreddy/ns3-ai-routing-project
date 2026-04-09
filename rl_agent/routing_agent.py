import random
import torch
import torch.optim as optim
from models.dqn import DQN

MAX_MEMORY = 10_000  # cap replay buffer size


class RoutingAgent:
    """
    RL agent using DQN for dynamic routing.
    """

    def __init__(self, state_size=65, action_size=5, lr=0.001):
        self.state_size = state_size
        self.action_size = action_size  # FIX 1: store action_size explicitly

        self.model = DQN(state_size, action_size)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01

        self.memory = []  # replay buffer

    def select_action(self, state):
        """
        state: tensor [1, state_size]
        Returns an integer action index.
        """
        if random.random() < self.epsilon:
            return random.randrange(self.action_size)  # FIX 1: use self.action_size, not fc3.out_features

        with torch.no_grad():
            q_values = self.model(state)  # [1, action_size]
            q_values = q_values[0]        # remove batch dim -> [action_size]

        return torch.argmax(q_values).item()

    def store(self, transition):
        """
        Store a transition in the replay buffer.
        Detaches tensors to prevent holding old computation graphs.
        Caps memory at MAX_MEMORY to avoid unbounded growth.  # FIX 2
        """
        state, action, reward, next_state, done = transition
        state = state.clone().detach()
        next_state = next_state.clone().detach()
        self.memory.append((state, action, reward, next_state, done))

        # FIX 2: cap replay buffer size
        if len(self.memory) > MAX_MEMORY:
            self.memory.pop(0)

    def train(self, batch):
        """
        Train the DQN on a batch of transitions.
        batch: list of (state, action, reward, next_state, done)
        """
        if not batch:
            return

        for state, action, reward, next_state, done in batch:
            # Ensure state has batch dim
            if state.dim() == 1:
                state = state.unsqueeze(0)
            if next_state.dim() == 1:
                next_state = next_state.unsqueeze(0)

            q_values = self.model(state)[0]  # [action_size]

            # FIX 3: build target entirely inside the graph where needed,
            # but keep the target value detached (standard DQN behaviour).
            with torch.no_grad():
                target_val = torch.tensor(reward, dtype=torch.float32)
                if not done:
                    next_q = self.model(next_state)[0]  # [action_size]
                    target_val = target_val + self.gamma * torch.max(next_q)

            loss = (q_values[action] - target_val) ** 2

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        # Decay epsilon after each training call
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
