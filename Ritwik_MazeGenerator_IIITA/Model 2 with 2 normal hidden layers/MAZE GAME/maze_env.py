class MazeEnv:
    def __init__(self, maze, start, goal):
        self.maze = maze
        self.start = start
        self.goal = goal
        self.maze_size = maze.shape
        self.current_state = None
        self.visited_states = set()
        self.game_steps = 0
        self.last_distance_to_goal = float('inf')
        self.reset()

    def __repr__(self):
        return ''

    def __str__(self):
        return ''

    def reset(self):
        self.current_state = self.start[0] * self.maze.shape[1] + self.start[1]
        self.visited_states = set()
        self.game_steps = 0
        self.last_distance_to_goal = self._calculate_distance(self.start)
        return self.current_state

    def _calculate_distance(self, position):
        """Calculate Manhattan distance from position to goal"""
        x, y = position[0], position[1]
        return abs(x - self.goal[0]) + abs(y - self.goal[1])
        
    def _get_position_from_state(self, state):
        """Convert state number to (x, y) position"""
        return (state // self.maze.shape[1], state % self.maze.shape[1])
        
    def step(self, action):
        self.game_steps += 1
        terminated, truncated, info = False, False, {'Success': False}
        
        # Get current position
        x, y = self._get_position_from_state(self.current_state)
        
        # Calculate new position based on action
        if action == 0:  # up
            next_x, next_y = max(0, x - 1), y
        elif action == 1:  # right
            next_x, next_y = x, min(self.maze.shape[1] - 1, y + 1)
        elif action == 2:  # down
            next_x, next_y = min(self.maze.shape[0] - 1, x + 1), y
        elif action == 3:  # left
            next_x, next_y = x, max(0, y - 1)
            
        # Check if next position is valid (not obstacle and within bounds)
        if (0 <= next_x < self.maze.shape[0] and 
            0 <= next_y < self.maze.shape[1] and 
            self.maze[next_x][next_y] == 0):  # 0 means free space
            
            # Update position
            prev_state = self.current_state
            self.current_state = next_x * self.maze.shape[1] + next_y
            
            # Check if reached goal
            if (next_x, next_y) == tuple(self.goal):
                reward = 5.0
                terminated = True
                info['Success'] = True
                self.game_steps = 0
            else:
                # Calculate distance-based reward
                current_dist = self._calculate_distance((next_x, next_y))
                reward = 0.0
                
                # Reward for getting closer to goal
                if current_dist < self.last_distance_to_goal:
                    reward += 0.07
                else:
                    reward -= 0.10
                    
                self.last_distance_to_goal = current_dist
                
                # Exploration bonus for new states
                if (next_x, next_y) not in self.visited_states:
                    reward += 0.05
                    self.visited_states.add((next_x, next_y))
                else:
                    reward -= 0.03  # Small penalty for revisiting
                    
                # Small step penalty to encourage efficiency
                reward -= 0.01
        else:
            # Penalty for hitting wall or going out of bounds
            reward = -0.75
            terminated = True
            self.game_steps = 0
        
        # Check for episode truncation (too many steps)
        if self.game_steps >= 200:
            truncated = True
            self.game_steps = 0
        
        return self.current_state, reward, terminated, truncated, info

    def _get_state(self):
        return self.current_state
