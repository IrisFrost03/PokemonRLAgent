import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random


# ── Neural network ────────────────────────────────────────────────────────────

class DQNNetwork(nn.Module):
    """
    Simple 3-layer MLP. Input is the 11-dim observation from PokemonEnv.
    Output is Q-values for each of the 4 actions.
    """
    def __init__(self, obs_size=11, action_size=4, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_size)
        )

    def forward(self, x):
        return self.net(x)


# ── Replay buffer ─────────────────────────────────────────────────────────────

class ReplayBuffer:
    """
    Stores (state, action, reward, next_state, done) tuples.
    Samples random mini-batches for training.
    """
    def __init__(self, capacity=50_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(dones)
        )

    def __len__(self):
        return len(self.buffer)


# ── DQN Agent ─────────────────────────────────────────────────────────────────

class DQNAgent:
    """
    Standard DQN with:
      - Experience replay
      - Target network (updated every `target_update` steps)
      - Epsilon-greedy exploration that decays over time
    """
    def __init__(
        self,
        obs_size=11,
        action_size=4,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        batch_size=64,
        target_update=200,      # steps between target network syncs
        buffer_capacity=50_000,
    ):
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.steps = 0

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Online network (trained every step) and target network (updated slowly)
        self.online_net = DQNNetwork(obs_size, action_size).to(self.device)
        self.target_net = DQNNetwork(obs_size, action_size).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()  # target net is never directly trained

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(buffer_capacity)

    def select_action(self, state, greedy=False):
        """
        Epsilon-greedy action selection.
        Pass greedy=True when evaluating / acting as a league opponent.
        """
        if not greedy and random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)

        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.online_net(state_t)
        return q_values.argmax(dim=1).item()

    def store(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self):
        """
        Sample a mini-batch and do one gradient update.
        Returns the loss value, or None if the buffer isn't full enough yet.
        """
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        states     = states.to(self.device)
        actions    = actions.to(self.device)
        rewards    = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones      = dones.to(self.device)

        # Current Q-values for the actions that were actually taken
        current_q = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q-values using Bellman equation
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + self.gamma * max_next_q * (1 - dones)

        loss = nn.MSELoss()(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping helps stabilise training
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10)
        self.optimizer.step()

        # Decay epsilon after each training step
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        # Periodically sync the target network
        self.steps += 1
        if self.steps % self.target_update == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return loss.item()

    def save(self, path):
        torch.save({
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "epsilon":    self.epsilon,
            "steps":      self.steps,
        }, path)
        print(f"[DQN] Saved to {path}")

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(checkpoint["online_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.epsilon = checkpoint.get("epsilon", self.epsilon_end)
        self.steps   = checkpoint.get("steps", 0)
        print(f"[DQN] Loaded from {path}")