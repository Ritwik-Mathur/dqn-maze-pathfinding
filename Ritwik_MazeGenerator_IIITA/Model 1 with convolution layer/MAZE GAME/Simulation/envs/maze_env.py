import numpy as np

class MazeEnv:
    def __init__(self, maze, start, goal):
        self.maze = maze
        self.start = tuple(start)
        self.goal = tuple(goal)
        self.agent_pos = self.start
        self.prev_pos = self.start  # Track previous position for direction reward
        self.maze_size = maze.shape[0] * maze.shape[1]
        self.state = self._get_state()
        
    def reset(self):
        self.agent_pos = self.start
        self.state = self._get_state()
        return self.state

    def _get_state(self):
        # Return a state representation that includes agent position and maze information
        state = np.zeros((2, self.maze.shape[0], self.maze.shape[1]))  # Create 3D array with channels first
        state[0, self.agent_pos[0], self.agent_pos[1]] = 1  # Agent position in first channel
        state[1, :, :] = self.maze  # Maze in second channel
        return state

    def step(self, action):
        x, y = self.agent_pos
        prev_pos = self.agent_pos
        
        if action == 0:  # up
            x -= 1
        elif action == 1:  # right
            y += 1
        elif action == 2:  # down
            x += 1
        elif action == 3:  # left
            y -= 1
    
        # Check boundaries and obstacles
        if 0 <= x < self.maze.shape[0] and 0 <= y < self.maze.shape[1] and self.maze[x][y] == 0:
            self.agent_pos = (x, y)
            reward = self._get_reward()
            wall_hit = False
        else:
            reward = -10  # Increased penalty for hitting wall or obstacle
            wall_hit = True  # Flag that wall was hit
            
        done = self.agent_pos == self.goal or wall_hit  # Episode ends if goal reached OR wall hit
        next_state = self._get_state()
        
        return next_state, reward, done

    def _get_reward(self):
        # Base reward components
        base_step_reward = -0.75  # Changed from -0.1 to -0.75 as requested
        
        # Distance-based reward
        dist_to_goal = abs(self.goal[0] - self.agent_pos[0]) + abs(self.goal[1] - self.agent_pos[1])
        distance_reward = -0.1 * dist_to_goal  # Negative reward based on distance to goal
        
        # Direction reward - encourage moving closer to goal
        prev_dist = abs(self.goal[0] - self.prev_pos[0]) + abs(self.goal[1] - self.prev_pos[1])
        current_dist = dist_to_goal
        if current_dist < prev_dist:
            direction_reward = 0.5  # Reward for moving closer to goal
        elif current_dist > prev_dist:
            direction_reward = -0.5  # Penalty for moving away from goal
        else:
            direction_reward = 0  # No change in distance
        
        # Goal reward
        if self.agent_pos == self.goal:
            goal_reward = 100  # Large reward for reaching goal
        else:
            goal_reward = 0
        
        # Combine all rewards
        total_reward = (base_step_reward + 
                       distance_reward + 
                       direction_reward + 
                       goal_reward)
        
        # Store current position as previous for next step
        self.prev_pos = self.agent_pos
        
        return total_reward
