import h5py
import numpy as np
import matplotlib.pyplot as plt

def load_sample(h5_file, sample_idx):
    """Load a single sample from the HDF5 file."""
    sample_group = h5_file[f"dataset/sample_{sample_idx}"]
    pos = sample_group["pos"][:]
    vel = sample_group["vel"][:]
    fft_amp = sample_group["fft_amp"][:]
    label = h5_file["labels/labels"][sample_idx]
    return pos, vel, fft_amp, label

def reconstruct_trajectories(pos_scaled):
    """Reconstruct 2D trajectories from flattened position data."""
    # pos_scaled shape: (20, timesteps)
    # Reshape to (10 robots, 2 dimensions, timesteps)
    num_timesteps = pos_scaled.shape[1]
    trajectories = pos_scaled.reshape(10, 2, num_timesteps)
    return trajectories

def plot_trajectories(trajectories, labels, title, filename, time_window=30):
    """Plot trajectories with malicious agents highlighted."""
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Only plot first 'time_window' timesteps
    trajectories = trajectories[:, :, :time_window]
    
    malicious_indices = np.where(labels == 1)[0]
    benign_indices = np.where(labels == 0)[0]
    
    # Plot benign agents
    for idx in benign_indices:
        x = trajectories[idx, 0, :]
        y = trajectories[idx, 1, :]
        ax.plot(x, y, 'b-', alpha=0.6, linewidth=2.5, label='Benign' if idx == benign_indices[0] else '')
        ax.scatter(x[0], y[0], c='blue', s=200, marker='o', edgecolors='black', linewidths=2, zorder=5)
        ax.scatter(x[-1], y[-1], c='blue', s=200, marker='s', edgecolors='black', linewidths=2, zorder=5)
        # Add agent number at start
        ax.text(x[0], y[0], f' Agent {idx}', fontsize=11, verticalalignment='bottom', 
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7))
    
    # Plot malicious agents
    for idx in malicious_indices:
        x = trajectories[idx, 0, :]
        y = trajectories[idx, 1, :]
        ax.plot(x, y, 'r-', alpha=0.9, linewidth=3, label='Malicious' if idx == malicious_indices[0] else '')
        ax.scatter(x[0], y[0], c='red', s=250, marker='o', edgecolors='black', linewidths=2, zorder=5)
        ax.scatter(x[-1], y[-1], c='red', s=250, marker='s', edgecolors='black', linewidths=2, zorder=5)
        # Add agent number at start
        ax.text(x[0], y[0], f' Agent {idx}', fontsize=11, verticalalignment='bottom', 
                fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', alpha=0.8))
    
    ax.set_xlabel('X Position', fontsize=13, fontweight='bold')
    ax.set_ylabel('Y Position', fontsize=13, fontweight='bold')
    ax.set_title(f"{title} (First {time_window} timesteps = {time_window*0.01:.2f}s)", 
                 fontsize=15, fontweight='bold', pad=20)
    ax.legend(fontsize=12, loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.4, linestyle='--')
    ax.set_aspect('equal', adjustable='box')
    
    # Add text to explain markers
    ax.text(0.02, 0.98, 'Circle = Start\nSquare = End', transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Saved: {filename}")
    plt.close()

def main():
    # Open the HDF5 file
    with h5py.File("dataset.h5", "r") as f:
        # Calculate samples per class (6000 samples / 6 classes = 1000 per class)
        samples_per_class = 6000 // 6
        
        # Sample indices for 0, 1, and 4 malicious agents
        sample_configs = [
            (0, 0, "0 Malicious Agents"),      # First sample from class 0
            (samples_per_class, 1, "1 Malicious Agent"),  # First sample from class 1
            (samples_per_class * 4, 4, "4 Malicious Agents")  # First sample from class 4
        ]
        
        # Set time window (number of timesteps to plot)
        time_window = 30  # Only 0.3 seconds of trajectory
        
        for sample_idx, n_malicious, title in sample_configs:
            print(f"Processing sample {sample_idx} ({title})...")
            
            # Load sample data
            pos, vel, fft_amp, labels = load_sample(f, sample_idx)
            
            # Reconstruct trajectories from position data
            trajectories = reconstruct_trajectories(pos)
            
            # Create filename
            filename = f"trajectory_{n_malicious}_malicious.png"
            
            # Plot and save
            plot_trajectories(trajectories, labels, title, filename, time_window=time_window)
            
            # Print malicious agent indices
            malicious_indices = np.where(labels == 1)[0]
            print(f"  Malicious agents: {malicious_indices.tolist()}")

if __name__ == "__main__":
    main()