import numpy as np
from numpy.fft import fft
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import csv
import h5py

NUM_ROBOTS = 10
DT = 1 / 100
T_FINAL = 5.0
TIMESTEPS = int(T_FINAL / DT)

NUM_TRAJECTORIES = 6000
MALICIOUS_RANGE = range(0, 6)

np.random.seed(28)

def generate_adjacency(num_robots, connection_prob=0.4):
    A = (np.random.rand(num_robots, num_robots) < connection_prob).astype(float)
    np.fill_diagonal(A, 0)
    return A

def simulate_trajectory(num_robots=10, timesteps=500, num_malicious=2, h=0.1, q=0.01):
    positions = np.random.uniform(-1,1,size=(num_robots, 2))
    traj = np.zeros((timesteps, num_robots, 2))
    A = generate_adjacency(num_robots)
    D = np.sum(A, axis=1, keepdims=True) + 1e-6
    b = np.random.randn(num_robots, 2) * 0.1
    malicious_idx = np.random.choice(num_robots, num_malicious, replace=False)
    for t in range(timesteps):
        traj[t] = positions.copy()
        w = np.random.normal(0, np.sqrt(q), size=(num_robots, 2))
        new_p = np.zeros_like(positions)
        for i in range(num_robots):
            if i in malicious_idx:
                new_p[i]=positions[i] + np.random.normal(0.1, np.sqrt(q), size=2)
            else:
                neighbors = A[i]>0
                consensus = np.sum(A[i, neighbors, None] * positions[neighbors], axis=0)
                new_p[i] = (1-h)*positions[i]+(h/D[i])*(consensus+b[i])+w[i]
        positions = new_p
    return traj, malicious_idx

def compute_features(traj):
    pos = traj.transpose(0, 2, 1)
    
    vel = np.diff(pos, axis=0, prepend=pos[0:1])
    pos = pos.transpose(1, 2, 0).reshape(20, -1)
    vel = vel.transpose(1, 2, 0).reshape(20, -1)
    
    fft_amp = np.abs(fft(pos, axis=1))
    fft_amp = fft_amp[:, :fft_amp.shape[1]//2]
    
    return pos, vel, fft_amp

def scale_features(pos, vel):
    scaler = MinMaxScaler(feature_range=(-1, 1))
    pos_scaled = np.zeros_like(pos)
    vel_scaled = np.zeros_like(vel)
    
    for i in range(20):
        pos_scaled[i] = scaler.fit_transform(pos[i].reshape(-1, 1)).flatten()
        vel_scaled[i] = scaler.fit_transform(vel[i].reshape(-1, 1)).flatten()
    
    return pos_scaled, vel_scaled

def generate_dataset(n_samples=6000):
    dataset = []
    labels = []
    samples_per_class = n_samples//len(MALICIOUS_RANGE)
    for n_mal in MALICIOUS_RANGE:
        print(f"{n_mal}th class")
        for i in range(samples_per_class):
            print(f"{(i/samples_per_class)*100:.2f}", end='\r', flush=True)
            traj, mal_idx = simulate_trajectory(num_malicious=n_mal)
            pos, vel, fft_amp = compute_features(traj)
            pos, vel = scale_features(pos, vel)
            dataset.append((pos, vel, fft_amp))
            num_robots = traj.shape[1]
            label = np.zeros(num_robots)
            label[mal_idx] = 1
            labels.append(label)
    return dataset, labels

def main():
    dataset, labels = generate_dataset() # add parameter n_samples if needed which is number of samples to generate
    labels_array = np.array(labels)

    with open("val_dataset.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pos", "vel", "fft_amp", "labels"])
        for (pos, vel, fft_amp), label in zip(dataset, labels):
            writer.writerow([
                pos.flatten().tolist(), 
                vel.flatten().tolist(), 
                fft_amp.flatten().tolist(), 
                label.tolist()
            ])

    with h5py.File("val_dataset.h5", "w") as f:
        dataset_group = f.create_group("dataset")
        labels_group = f.create_group("labels")

        for i, (pos, vel, fft_amp) in enumerate(dataset):
            sample_group = dataset_group.create_group(f"sample_{i}")
            sample_group.create_dataset("pos", data=pos)
            sample_group.create_dataset("vel", data=vel)
            sample_group.create_dataset("fft_amp", data=fft_amp)

        labels_group.create_dataset("labels", data=labels_array)

if __name__ == "__main__":
    main()



