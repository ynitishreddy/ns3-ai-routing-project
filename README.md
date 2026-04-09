# 🚀 AI-Based Traffic Prediction & Energy-Aware Routing (NS-3)

## 📌 Overview

This project implements an intelligent routing framework that integrates **traffic prediction using LSTM** and **routing optimization using Deep Q-Network (DQN)** in an NS-3 simulation environment.

The system dynamically adapts routing decisions based on predicted traffic conditions to **minimize energy consumption while improving network performance**.

---

## 🧠 Key Idea

Traditional routing protocols:

* Use shortest path ❌
* Ignore energy ❌
* Ignore future traffic ❌

👉 Proposed system:

* Predicts traffic using **LSTM**
* Optimizes routing using **Reinforcement Learning (DQN)**
* Minimizes energy consumption ✅

---

## 🏗️ System Architecture

![System Architecture](images/system_architecture.png)

*Figure: Architecture showing NS-3 simulation integrated with LSTM traffic prediction and DQN-based routing.*

---

## 🤖 Models Used

### 📊 LSTM Model

* Input: Queue length, data rate, delay
* Output: Future congestion prediction
* Sequence Length: 8 timesteps
* Hidden Units: 64

---

### 🎯 DQN Agent

* State Space: 65 dimensions
* Action Space: 5 (next-hop nodes)
* Policy: Epsilon-Greedy
* Uses Experience Replay

---

## 📁 Project Structure

```
experiments/    → Simulation scripts  
models/         → LSTM & DQN models  
rl_agent/       → RL agent implementation  
utils_new/      → Data preprocessing & utilities  
results/        → Output metrics and logs  
```

---

## ⚙️ Setup Instructions

### 1. Install NS-3

Download from: https://www.nsnam.org/

### 2. Clone Repository

```
git clone https://github.com/your-username/ns3-ai-routing-project.git
```

### 3. Integrate with NS-3

Copy project files into NS-3 directory:

```
cp -r * ns-3/
```

### 4. Install Dependencies

```
pip install -r requirements.txt
```

### 5. Build NS-3

```
./waf build
```

### 6. Run Simulation

```
./waf --run scratch/your-script
```

---

## 📊 Results & Performance

![Results](images/results.png)

*Figure: Performance comparison showing improvements in delay, throughput, packet loss, and energy consumption.*

### ✅ Key Improvements

* 📈 +26.6% improvement in cumulative reward
* ⚡ 20.0% reduction in delay
* 🚀 +28.2% increase in throughput
* 📉 47.1% reduction in packet loss
* 🔋 **66.7% reduction in energy consumption**

---

## 🔋 Energy Efficiency

The system reduces energy consumption by:

* Avoiding congested paths
* Turning off underutilized links
* Intelligent routing decisions

👉 Energy reduced from **96.41 J → 16.05 J**

---

## 📊 Evaluation Metrics

* Throughput
* End-to-End Delay
* Packet Loss
* Energy Consumption
* Cumulative Reward

---

## 🔍 Key Contributions

✔ LSTM-based traffic prediction
✔ DQN-based routing optimization
✔ Energy-aware routing in NS-3
✔ Integration with ns3-gym

---

## 🔮 Future Work

* Real-world deployment
* SDN integration
* Advanced deep learning models (Transformers)
* Optimization for large-scale networks

---

