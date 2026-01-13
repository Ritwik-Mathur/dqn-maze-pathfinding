import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import matplotlib

matplotlib.use('Agg')  # Use non-interactive backend for continuous plotting

def update_plots(df, episode_count):
    """
    Update training plots with new data
    """
    plots_dir = 'training_plots'
    os.makedirs(plots_dir, exist_ok=True)
    
    # Get episode numbers for x-axis
    episodes = df['Episode'].values
    
    try:
        # 1. Loss per Episode
        plt.figure(figsize=(12, 6))
        plt.plot(episodes, df['Loss'], 'b-', alpha=0.7, label='Loss')
        plt.title(f'Loss per Episode (Episode {episode_count})')
        plt.xlabel('Episodes')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'loss.png'), dpi=300)
        plt.close()

        # 2. Episode Length
        plt.figure(figsize=(10, 6))
        plt.plot(df['Episode Length'])
        plt.title("Episode Length per Episode")
        plt.xlabel("Episodes")
        plt.ylabel("Episode Length")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'episode_length.png'), dpi=300)
        plt.close()

        # 3. Returns
        plt.figure(figsize=(12, 6))
        plt.plot(episodes, df['Return'], 'g-', alpha=0.7, label='Return')
        plt.title(f'Returns (Episode {episode_count})')
        plt.xlabel('Episodes')
        plt.ylabel('Return')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'returns.png'), dpi=300)
        plt.close()

        # 4. Epsilon
        plt.figure(figsize=(12, 6))
        plt.plot(episodes, df['Epsilon'], 'm-', alpha=0.7, label='Epsilon')
        plt.title(f'Epsilon Decay (Episode {episode_count})')
        plt.xlabel('Episodes')
        plt.ylabel('Epsilon')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'epsilon.png'), dpi=300)
        plt.close()

        # 5. Cumulative Reward
        plt.figure(figsize=(12, 6))
        plt.plot(episodes, df['Cumulative Reward'], 'c-', alpha=0.7, label='Cumulative Reward')
        plt.title(f'Cumulative Reward (Episode {episode_count})')
        plt.xlabel('Episodes')
        plt.ylabel('Cumulative Reward')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'cumulative_reward.png'), dpi=300)
        plt.close()

        return True
    except Exception as e:
        print(f"Warning: Could not update plots: {str(e)}")
        return False
