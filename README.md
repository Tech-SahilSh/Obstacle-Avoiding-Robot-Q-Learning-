# 🤖 Obstacle Avoiding Robot (Q-Learning)

## 📖 Description
This project simulates an obstacle-avoiding robot using Reinforcement Learning (Q-Learning).  
The robot (agent) learns how to navigate from a starting position to a goal while avoiding obstacles in a grid-based environment.  

The system improves its decision-making over time through training and rewards, demonstrating how machines can learn optimal paths without explicit programming.

---

## 🎥 Demo Preview

### ▶️ Watch Full Video
[▶️ Click to Watch Demo](https://github.com/Tech-SahilSh/Obstacle-Avoiding-Robot-Q-Learning-/edit/main/output.mp4)

---

## ⚙️ Components / Modules

### 1. Grid Environment (Robot World)
- Represents the robot’s working area as a grid  
- Random obstacles are placed in the environment  
- Ensures a valid path using BFS algorithm  

### 2. Q-Learning Agent
- Learns using Q-table (state-action values)  
- Uses epsilon-greedy strategy (exploration vs exploitation)  
- Updates knowledge using reward-based learning  

### 3. Training System
- Multi-level difficulty with increasing obstacles  
- Tracks performance metrics:
  - Rewards  
  - Steps taken  
  - Success rate  

### 4. Visualization Module
- Real-time simulation using Matplotlib  
- Displays:
  - Robot movement  
  - Path taken  
  - Obstacles  
  - Goal position  

### 5. Logging System
- Saves training data into CSV files  
- Stores:
  - Episode logs  
  - Learned Q-table  

---

## 🛠️ Technologies / Libraries Used

- Python  
- NumPy  
- Matplotlib  
- Pandas  
- Collections (Deque)  
- OS & Time  

---

## 🚀 Working of the Project

1. A grid environment is created with random obstacles  
2. BFS ensures that a valid path exists between start and goal  
3. The agent begins learning using Q-Learning  
4. At each step:
   - Chooses an action (explore or exploit)  
   - Moves in the grid  
   - Receives reward/penalty  
   - Updates Q-table  
5. Training continues over multiple episodes and levels  
6. After training:
   - The robot navigates using learned optimal policy  
7. Graphs display:
   - Reward improvement  
   - Success rate  
   - Exploration decay  

---

## 📊 Output

- Real-time simulation window  
- Training progress graphs  
- Logs saved in `/logs` folder:
  - `episode_records.csv`  
  - `q_table.csv`  

---

## 📚 What I Learned

- Fundamentals of Reinforcement Learning  
- Q-Learning algorithm implementation  
- Exploration vs exploitation trade-off  
- Grid-based environment modeling  
- Data visualization using Matplotlib  
- Performance tracking and logging  

---

## ▶️ How to Run

### Step 1: Install Python
Download from: https://www.python.org/

### Step 2: Install Required Libraries
```bash
pip install numpy matplotlib pandas
