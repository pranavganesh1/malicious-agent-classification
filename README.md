# Malicious Agent Classification In Multi-Agent Formation Control

## Objective

Within a multi-agent system, we need to detect malicious agents that are behaving abnormally. In such systems, multiple agents (such as robots or drones) work together to achieve a common formation or goal. However, some agents may act against the system's objectives due to faults, attacks, or adversarial control. The challenge is to accurately identify these malicious agents based on their behavior or interactions, ensuring the overall system remains robust and secure. 

## Usage

Create a python virtual environment

Install dependencies

```
pip install -r requirements.txt
```

```
python main.py --model \<model="cnn" or "lstm"\> --weights \<filename of saved model\> --dataset \<filename of dataset\>
```

Example usage
```
python main.py --model lstm --weights HyNetLSTM.pth --dataset val_dataset.h5 
```

## Dataset

We have generated a synthetic dataset using these conditions:

- All robots follow first order dynamics

    ![First order dynamics](images/first-order-dynamics.png)
    
- The control law followed by these robots is

    ![Control law](images/control-law.png)

- The malicious agents follow brownian motion with

    ![Brownian motion](images/brownian-motion.png)

---

### Usage - generator.py
Change the number of samples if you want to (default is 6000) in this line 86
```
dataset, labels = generate_dataset(n_samples=6000) # add parameter n_samples if needed which is number of samples to generate
```
Then run

```
python generator.py
```

### The dataset consists of:

- The trajectories (essentially the x,y positions) of 10 robot positions over 5 seconds sampled at 100Hz
- 6000 samples were generated for this dataset
- The features include trajectories, velocities and the position FFT (Fast fourier transform)
- The trajectories and velocities are already min max scaled for better generalization in the range (-1,1)

The code to generate the dataset can be found in the generator.py

Since the dataset is in gigabytes, a sample dataset is uploaded in this repository

## Training the model

### Usage - train.py
Comment out the model you do not want to train in the lines 182 - 188

```
# Train LSTM model
model = HyNetLSTM().to(device)
train(100, model)

# Train CNN model
model = HyNetCNN().to(device)
train(100, model)
```
Then run
```
python train.py
```

### Methods Used

Two methods were used to train this model
- A hybrid CNN architecture (Convolutional Neural Network)
- A hybrid LSTM architecture (Long Short Term Memory)

### The hybrid CNN architecture network

![CNN architecture](images/cnn-arch.png)

### The hybrid LSTM architecture network

![LSTM architecture](images/lstm-arch.png)
<!-- 
## Results
The saved models were tested on a completely new generated dataset of 2000 samples

- CNN architecture

  Loss: 0.1709

  Accuracy: 93.20%

  Precision: 0.8925

  Recall (Sensitivity): 0.8278

  Specificity: 0.9668

  F1-Score: 0.8590

  Average Precision (AP): 0.9352


  Confusion Matrix:

    - True Negatives:  14487
    
    - False Positives: 498
    
    - False Negatives: 860
    
    - True Positives:  4135

  ![CNN Confusion Matrix](images/cnn_confusion_matrix.png)

  Precision vs recall
  ![Precision recall curve](images/cnn_precision_recall_curve.png)

---

- LSTM architecture

  Loss: 0.1367

  Accuracy: 95.77%

  Precision: 0.9289

  Recall (Sensitivity): 0.8997

  Specificity: 0.9770

  F1-Score: 0.9141

  Average Precision (AP): 0.9672
  
  Confusion Matrix:

    - True Negatives:  14641

    - False Positives: 344

    - False Negatives: 501

    - True Positives:  4494

    ![LSTM Confusion Matrix](images/lstm_confusion_matrix.png)

    Precision vs recall
    ![Precision recall curve](images/lstm_precision_recall_curve.png)

--- -->
