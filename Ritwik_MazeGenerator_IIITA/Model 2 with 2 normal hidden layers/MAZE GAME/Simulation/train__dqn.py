import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
from envs.maze_env import MazeEnv
from model import NormalDQN

def train_normal_dqn():
    # Load maze from .npy file
    maze = np.load("/Users/pragya/Desktop/dueiling/maze_grid.npy")  # Correct path to the .npy file
    start = [0, 0]  # Define the starting position
    goal = [maze.shape[0] - 1, maze.shape[1] - 1]  # Define the goal position (bottom-right corner)

    # Initialize environment
    env = MazeEnv(maze, start, goal)

    # Initialize Normal DQN model
    state_size = env.maze_size
    action_size = 4  # up, right, down, left
    model = NormalDQN(state_size, action_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()

    # Training parameters
    episodes = 1000
    gamma = 0.99  # Discount factor
    epsilon = 1.0  # Exploration rate
    epsilon_decay = 0.995
    epsilon_min = 0.01

    for episode in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0

        while not done:
            # Epsilon-greedy action selection
            if np.random.rand() < epsilon:
                action = np.random.choice(action_size)  # Random action
            else:
                state_tensor = torch.tensor([state], dtype=torch.float32)
                q_values = model(state_tensor)
                action = torch.argmax(q_values).item()

            # Perform action in the environment
            next_state, reward, done = env.step(action)
            total_reward += reward

            # Compute target Q-value
            next_state_tensor = torch.tensor([next_state], dtype=torch.float32)
            target = reward
            if not done:
                target += gamma * torch.max(model(next_state_tensor)).item()

            # Update model
            state_tensor = torch.tensor([state], dtype=torch.float32)
            q_values = model(state_tensor)
            target_tensor = q_values.clone()
            target_tensor[0][action] = target

            optimizer.zero_grad()
            loss = criterion(q_values, target_tensor)
            loss.backward()
            optimizer.step()

            state = next_state

        # Decay epsilon
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        print(f"Episode {episode + 1}/{episodes}, Total Reward: {total_reward}")

if __name__ == "__main__":
    train_normal_dqn()