import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import datetime
import random
from collections import deque
import os
import traceback

# Neural Network for Normal DQN
class NormalDQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(NormalDQN, self).__init__()
        self.action_size = action_size
        
        channels, height, width = state_size
        
        # Calculate input size for the first fully connected layer
        self.input_size = channels * height * width
        
        # Define the network architecture with fully connected layers
        self.fc1 = nn.Linear(self.input_size, 512)  
        self.fc2 = nn.Linear(512, 256)             
        self.fc3 = nn.Linear(256, 128)             
        
        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(128, 64),                     
            nn.ReLU(),
            nn.Linear(64, 32),                      
            nn.ReLU(),
            nn.Linear(32, 1)                        
        )
        
        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 64),                     
            nn.ReLU(),
            nn.Linear(64, 32),                      
            nn.ReLU(),
            nn.Linear(32, action_size)              
        )
    
    def forward(self, x):
        # Ensure input is 4D tensor: [batch_size, channels, height, width]
        if x.dim() == 5:  # If we have [1, 1, 2, 15, 15]
            x = x.squeeze(1)  # Remove extra dimension
        
        x = x.float()
        # Flatten the input
        x = x.view(x.size(0), -1)
        
        # Pass through fully connected layers
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))  

        value = self.value_stream(x)
        advantage = self.advantage_stream(x)
        return value + (advantage - advantage.mean(dim=1, keepdim=True))


# Agent for Normal DQN
class NormalDQNAgent(object):
    def __init__(self, state_size, action_size, maze_shape, epsilon_start=1.0, epsilon_min=0.01, epsilon_decay=0.9997):
        self.state_size = state_size
        self.action_size = action_size
        self.maze_shape = maze_shape
        
        self.policy_net = NormalDQN(state_size, action_size)
        self.target_net = NormalDQN(state_size, action_size)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=0.001)
        self.memory = deque(maxlen=10000)
        self.batch_size = 64
        self.gamma = 0.99
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        
        try:
            os.makedirs('models', exist_ok=True)
            file_path = 'models/best_model.pth'
            if os.path.isfile(file_path):
                checkpoint = torch.load(file_path)
                self.policy_net.load_state_dict(checkpoint['model_state_dict'])
                self.target_net.load_state_dict(checkpoint['model_state_dict'])

        except:
            pass

    def remember(self, state, action, reward, next_state, done):
        # Ensure states are torch tensors with correct shape
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state)
            if state.dim() == 3:  # [2, 15, 15]
                state = state.unsqueeze(0)  # [1, 2, 15, 15]
        if isinstance(next_state, np.ndarray):
            next_state = torch.FloatTensor(next_state)
            if next_state.dim() == 3:  # [2, 15, 15]
                next_state = next_state.unsqueeze(0)  # [1, 2, 15, 15]

        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        # Epsilon-greedy action selection
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
            
        # Convert state to torch tensor and ensure correct shape [1, 2, 15, 15]
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state)

        if isinstance(state, torch.Tensor):
            if state.dim() == 3:  # [2, 15, 15]
                state = state.unsqueeze(0)  # [1, 2, 15, 15]
            elif state.dim() == 4:
                pass  # Already okay
            else:
                raise ValueError(f"Unexpected state shape: {state.shape}")

        with torch.no_grad():
            q_values = self.policy_net(state)
        return q_values.argmax().item()

    def save_model(self, episode_count, episode_reward, total_reward):
        try:
            torch.save({
                'model_state_dict': self.policy_net.state_dict(),
                'epsilon': self.epsilon
            }, 'models/dqn_model.pth')
        except:
            pass

    def save_best_model(self, episode_count, episode_reward, total_reward):
        try:
            torch.save({
                'model_state_dict': self.policy_net.state_dict(),
                'epsilon': self.epsilon,
                'episode_count': episode_count,
                'episode_reward': episode_reward,
                'total_reward': total_reward
            }, 'models/best_model.pth')
        except Exception as e:
            print(f"Error saving best model: {str(e)}")
            print(f"Detailed error: {traceback.format_exc()}")

    def __repr__(self):
        return ''

    def __str__(self):
        return ''

    def replay(self):
        if len(self.memory) < self.batch_size:
            return 0.0  # Return 0.0 when not enough samples
            
        # Sample minibatch
        minibatch = random.sample(self.memory, self.batch_size)
        
        # Prepare tensors
        states = torch.stack([torch.FloatTensor(s[0]) for s in minibatch])
        actions = torch.LongTensor([int(s[1]) for s in minibatch])  # Convert action to int
        rewards = torch.FloatTensor([s[2] for s in minibatch])
        next_states = torch.stack([torch.FloatTensor(s[3]) for s in minibatch])
        dones = torch.FloatTensor([s[4] for s in minibatch])
        
        # Get Q-values from policy network
        q_values = self.policy_net(states)
        
        # Get next Q-values from target network
        next_q_values = self.target_net(next_states)
        
        # Calculate target values
        target = rewards + self.gamma * next_q_values.max(1)[0] * (1 - dones)
        
        # Create target tensor
        target_f = q_values.clone()
        
        # Update target values for the selected actions
        for i in range(self.batch_size):
            target_f[i, actions[i]] = target[i]
        
        # Calculate loss
        loss = nn.MSELoss()(q_values, target_f)
        
        # Backpropagation
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay



# Preprocessing function
def preprocess_state(state, maze_shape):
    agent_pos = np.where(state[0] == 1)
    if len(agent_pos[0]) > 0:
        pos = (agent_pos[0][0], agent_pos[1][0])
        state_tensor = np.zeros((2, maze_shape[0], maze_shape[1]))
        state_tensor[0, pos[0], pos[1]] = 1
        state_tensor[1] = state[1]
        return torch.FloatTensor(state_tensor).unsqueeze(0)  # Add batch dimension
    return torch.FloatTensor(np.zeros((2, maze_shape[0], maze_shape[1]))).unsqueeze(0)  # Add batch dimension
