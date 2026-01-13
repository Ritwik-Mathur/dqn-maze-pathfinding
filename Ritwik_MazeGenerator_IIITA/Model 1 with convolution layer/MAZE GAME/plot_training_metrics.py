import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
from pathlib import Path

# Create training_plots directory if it doesn't exist
plots_dir = Path('training_plots')
plots_dir.mkdir(exist_ok=True)

def find_latest_metrics_file():
    """Find the most recent metrics file"""
    metrics_files = list(Path('.').glob('metrics_data_*.xlsx'))
    if not metrics_files:
        return None
    return max(metrics_files, key=os.path.getmtime)

try:
    # Find and read the latest metrics file
    metrics_file = find_latest_metrics_file()
    if not metrics_file:
        raise FileNotFoundError("No metrics file found. Please run the training script first.")
    
    print(f"Reading metrics from: {metrics_file}")
    df = pd.read_excel(metrics_file)
    
    # Set up plot parameters
    plt.rcParams['figure.figsize'] = (12, 6)
    plt.rcParams['font.size'] = 12
    
    # Calculate max episode for x-axis limits
    max_episode = df['episode'].max()
    x_ticks = np.linspace(0, max_episode, min(10, max_episode), dtype=int)

    # 1. Loss per Episode
    plt.figure()
    try:
        plt.plot(df['episode'], df['loss'], 'b-', alpha=0.7)
        plt.title('Loss per Episode')
        plt.xlabel('Episodes')
        plt.ylabel('Loss')
        plt.xticks(x_ticks)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / 'temporal_difference.png')
        plt.close()
    except Exception as e:
        print(f"Warning: Could not plot loss: {e}")

    # 2. Steps per Episode
    plt.figure()
    try:
        plt.plot(df['episode'], df['steps'], 'r-', alpha=0.7)
        plt.title('Steps per Episode')
        plt.xlabel('Episodes')
        plt.ylabel('Steps')
        plt.xticks(x_ticks)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / 'steps.png')
        plt.close()
    except Exception as e:
        print(f"Warning: Could not plot steps: {e}")

    # 4. Epsilon per Episode
    if 'epsilon' in df.columns:
        plt.figure()
        try:
            plt.plot(df['episode'], df['epsilon'], 'm-', alpha=0.7)
            plt.title('Epsilon per Episode')
            plt.xlabel('Episodes')
            plt.ylabel('Epsilon')
            plt.xticks(x_ticks)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(plots_dir / 'epsilon.png')
            plt.close()
        except Exception as e:
            print(f"Warning: Could not plot epsilon: {e}")

    # 5. Episode Length per Episode
    plt.figure()
    try:
        # For better visualization with many episodes, we'll use a line plot with markers
        # and downsample if there are too many points
        if len(df) > 1000:
            # Downsample for better performance
            step = len(df) // 1000
            df_sampled = df.iloc[::step].copy()
            plt.plot(df_sampled['episode'], df_sampled['steps'], 'b-', alpha=0.7, linewidth=0.8, marker='o', markersize=2)
        else:
            plt.plot(df['episode'], df['steps'], 'b-', alpha=0.7, linewidth=0.8, marker='o', markersize=2)
        
        plt.title('Episode Length per Episode')
        plt.xlabel('Episodes')
        plt.ylabel('Episode Length (steps)')
        plt.xticks(x_ticks)
        plt.grid(True, alpha=0.3)
        
        # Set y-axis limits with some padding
        y_max = min(200, df['steps'].max() * 1.1)  # Cap at 200 or 10% above max
        plt.ylim(0, y_max)
        
        plt.tight_layout()
        plt.savefig(plots_dir / 'episode_lengths.png')
        plt.close()
    except Exception as e:
        print(f"Warning: Could not plot episode lengths: {e}")
    
    # 6. Cumulative Reward per Episode with Smoothing
    plt.figure()
    try:
        # Calculate running total of rewards
        cumulative_rewards = []
        running_total = 0
        for reward in df['total_reward']:
            running_total += reward
            cumulative_rewards.append(running_total)
        
        # Smooth the rewards using rolling mean
        rewards_series = pd.Series(cumulative_rewards)
        rewards_smoothed = rewards_series.rolling(window=20, min_periods=1).mean()
        
        # Plot the cumulative rewards
        plt.plot(df['episode'], cumulative_rewards, 'b-', alpha=0.3, label='Raw Reward')
        plt.plot(df['episode'], rewards_smoothed, 'r-', alpha=0.9, linewidth=2, label='Smoothed (window=20)')
        
        plt.title('Cumulative Reward per Episode')
        plt.xlabel('Episodes')
        plt.ylabel('Cumulative Returns')
        plt.xticks(x_ticks)
        plt.legend()
        plt.grid(alpha=0.3)
        
        # Set y-axis limits with some padding
        y_min = min(cumulative_rewards) * 1.1  # Add 10% padding
        y_max = max(cumulative_rewards) * 1.1
        plt.ylim(y_min, y_max if y_max < 0 else 0)  # Cap at 0 if positive
        
        # Add a horizontal line at y=0 for reference
        plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        
        # Add grid and finalize the plot
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / 'cumulative_rewards.png')
        plt.close()
    except Exception as e:
        print(f"Warning: Could not plot cumulative rewards: {e}")

    # 6. Goal Reached (scatter plot)
    if 'goal_reached' in df.columns:
        plt.figure()
        try:
            goal_reached = df[df['goal_reached'] == True]
            if not goal_reached.empty:
                plt.scatter(goal_reached['episode'], np.ones(len(goal_reached)), 
                           alpha=0.5, label='Goal Reached')
                plt.title('Episodes Where Goal Was Reached')
                plt.xlabel('Episodes')
                plt.yticks([])
                plt.xticks(x_ticks)
                plt.legend()
                plt.tight_layout()
                plt.savefig(plots_dir / 'goal_reached.png')
                plt.close()
        except Exception as e:
            print(f"Warning: Could not plot goal reached: {e}")

    # 6. Returns per Episodes
    plt.figure()
    try:
        if 'total_reward' in df.columns:
            plt.plot(df['episode'], df['total_reward'], 'g-', alpha=0.7)
            plt.title('Returns per Episodes')
            plt.xlabel('Episodes')
            plt.ylabel('Returns')
            plt.xlim(0, 5000)
            # Auto-scale y-axis to show the full range of returns
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(plots_dir / 'returns_per_episode.png')
            plt.close()
        else:
            print("Warning: 'total_reward' column not found in the data")
    except Exception as e:
        print(f"Warning: Could not plot returns per episode: {e}")

    # 7. Epsilon Decay per Episode (using actual values from training)
    plt.figure()
    try:
        if 'epsilon' in df.columns:
            plt.plot(df['episode'], df['epsilon'], 'b-', linewidth=2, alpha=0.7)
            plt.title('Epsilon Decay per Episode')
            plt.xlabel('Episodes')
            plt.ylabel('Epsilon Value')
            plt.xticks(x_ticks)
            plt.grid(True, alpha=0.3)
            
            # Add horizontal line at final epsilon value for reference
            final_epsilon = df['epsilon'].iloc[-1]
            plt.axhline(y=final_epsilon, color='r', linestyle='--', 
                       label=f'Final ε = {final_epsilon:.3f}')
            
            plt.legend()
            plt.tight_layout()
            plt.savefig(plots_dir / 'epsilon_decay.png')
            plt.close()
        else:
            print("Warning: 'epsilon' column not found in the data")
    except Exception as e:
        print(f"Warning: Could not plot epsilon decay: {e}")

    print(f"\nAll plots have been generated in the '{plots_dir}' directory!")

except Exception as e:
    print(f"Error generating plots: {e}")
    sys.exit(1)
