import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")   # no GUI window: avoids clashing with pygame
import matplotlib.pyplot as plt

from snakeai import SnakeGame   # your game file: snakeai.py in the same folder

MAX_MEMORY = 100_000   # how many past experiences to remember
BATCH_SIZE = 1000      # how many to replay per training step
LR = 0.001             # learning rate
GAMMA = 0.9            # how much future rewards matter
NUM_GAMES = 300

RENDER = True          # True = watch the snake train, False = fast headless training
SPEED = 60             # frames per second while watching (raise it to train faster)


class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(11, 256),
            nn.ReLU(),
            nn.Linear(256, 3),
        )

    def forward(self, x):
        return self.net(x)


class Agent:
    def __init__(self):
        self.n_games = 0
        self.memory = deque(maxlen=MAX_MEMORY)
        self.model = QNet()
        self.optimizer = optim.Adam(self.model.parameters(), lr=LR)
        self.loss_fn = nn.MSELoss()

    def get_action(self, state):
        epsilon = max(0, 80 - self.n_games)      # explore less as games pass
        action = [0, 0, 0]
        if random.randint(0, 200) < epsilon:
            move = random.randint(0, 2)           # random move (explore)
        else:
            with torch.no_grad():
                q = self.model(torch.tensor(state, dtype=torch.float))
            move = torch.argmax(q).item()         # best move (exploit)
        action[move] = 1
        return action

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_step(self, states, actions, rewards, next_states, dones):
        states = torch.tensor(np.array(states), dtype=torch.float)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float)
        action_idx = torch.tensor(np.array(actions)).argmax(dim=1)  # [0,1,0] -> 1
        rewards = torch.tensor(rewards, dtype=torch.float)
        dones = torch.tensor(dones, dtype=torch.float)

        # Q-value the network predicted for the action we actually took
        q_pred = self.model(states).gather(1, action_idx.unsqueeze(1)).squeeze(1)

        # Bellman target: reward + gamma * best Q of the next state
        with torch.no_grad():
            q_next = self.model(next_states).max(dim=1).values
            q_target = rewards + GAMMA * q_next * (1 - dones)   # no future if game over

        loss = self.loss_fn(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def train_short_memory(self, state, action, reward, next_state, done):
        # learn from the single step that just happened
        self.train_step([state], [action], [reward], [next_state], [done])

    def train_long_memory(self):
        # replay a random batch of old experiences
        batch = random.sample(self.memory, min(len(self.memory), BATCH_SIZE))
        states, actions, rewards, next_states, dones = zip(*batch)
        self.train_step(states, actions, rewards, next_states, dones)


def train():
    agent = Agent()
    game = SnakeGame(render=RENDER, speed=SPEED)
    scores, mean_scores = [], []
    total, record = 0, 0

    # the game draws these lists as a chart inside its own window
    game.chart_scores = scores
    game.chart_means = mean_scores

    for _ in range(NUM_GAMES):
        state = game.reset()
        done = False

        while not done:
            action = agent.get_action(state)
            next_state, reward, done = game.step(action)

            agent.train_short_memory(state, action, reward, next_state, done)
            agent.remember(state, action, reward, next_state, done)
            state = next_state

        agent.n_games += 1
        agent.train_long_memory()

        if game.score > record:
            record = game.score
            torch.save(agent.model.state_dict(), "best.pth")

        scores.append(game.score)
        total += game.score
        mean_scores.append(total / agent.n_games)
        print(f"Game {agent.n_games}  Score {game.score}  Record {record}")

    # save the final chart to disk
    plt.plot(scores, label="score")
    plt.plot(mean_scores, label="mean score")
    plt.xlabel("game")
    plt.ylabel("score")
    plt.legend()
    plt.savefig("training.png")
    print("Training done. Chart saved to training.png, best model saved to best.pth")


if __name__ == "__main__":
    train()