import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import deque
import pandas as pd
import os
import time

# ------------------------------
# Grid Environment for single level
# ------------------------------
class GridWorld:
    def __init__(self, size=8, n_obstacles=6, seed=None):
        self.size = size
        self.n_obstacles = n_obstacles
        self.seed = seed
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        self._make_obstacles()
        self.reset()

    def _make_obstacles(self):
        rng = random.Random(self.seed)
        max_cells = self.size * self.size
        max_obs = min(self.n_obstacles, max_cells - 2)
        tries = 0
        while True:
            cells = [(x, y) for x in range(self.size) for y in range(self.size)
                     if (x, y) != self.start and (x, y) != self.goal]
            obstacles = set(rng.sample(cells, max_obs))
            if bfs(self.start, self.goal, obstacles, self.size) is not None:
                self.obstacles = obstacles
                return
            tries += 1
            if tries > 200:
                max_obs = max(0, max_obs - 1)
                tries = 0

    def reset(self):
        self.agent_pos = self.start
        self.path = [self.agent_pos]
        return self._state_int(self.agent_pos)

    def _state_int(self, pos):
        x, y = pos
        return y * self.size + x

    def _int_state(self, s):
        x = s % self.size
        y = s // self.size
        return (x, y)

    def step(self, action):
        x, y = self.agent_pos
        moves = {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)}
        dx, dy = moves[action]
        nx, ny = x + dx, y + dy

        if not (0 <= nx < self.size and 0 <= ny < self.size):
            reward = -10
            done = False
            return self._state_int(self.agent_pos), reward, done

        if (nx, ny) in self.obstacles:
            reward = -10
            done = False
            return self._state_int(self.agent_pos), reward, done

        self.agent_pos = (nx, ny)
        self.path.append(self.agent_pos)
        if self.agent_pos == self.goal:
            reward = 20
            done = True
        else:
            reward = -0.2
            done = False
        return self._state_int(self.agent_pos), reward, done

    def render(self, ax, show_path=True):
        ax.clear()
        ax.set_xlim(0, self.size)
        ax.set_ylim(0, self.size)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor('#228B22')

        for (ox, oy) in self.obstacles:
            rect = patches.Rectangle((ox, oy), 1, 1, linewidth=1, edgecolor='black',
                                     facecolor='#7B3F00', hatch='///', alpha=0.9)
            ax.add_patch(rect)

        gx, gy = self.goal
        goal_rect = patches.Rectangle((gx, gy), 1, 1, linewidth=1, edgecolor='black', facecolor='gold')
        ax.add_patch(goal_rect)
        ax.text(gx + 0.12, gy + 0.36, "GOAL", fontsize=9, weight='bold', color='black')

        cx, cy = self.agent_pos
        car_shape = [(cx + 0.2, cy + 0.2), (cx + 0.8, cy + 0.2), (cx + 0.75, cy + 0.6),
                     (cx + 0.6, cy + 0.8), (cx + 0.4, cy + 0.8), (cx + 0.25, cy + 0.6)]
        car = patches.Polygon(car_shape, closed=True, facecolor='gray', edgecolor='black')
        ax.add_patch(car)

        if show_path and len(self.path) > 1:
            px, py = zip(*self.path)
            ax.plot(np.array(px) + 0.5, np.array(py) + 0.5, color='red', linewidth=2, alpha=0.8)


# ------------------------------
# BFS for obstacle placement
# ------------------------------
def bfs(start, goal, obstacles, size):
    q = deque()
    q.append((start, [start]))
    visited = set([start])
    while q:
        pos, path = q.popleft()
        if pos == goal:
            return path
        x, y = pos
        for dx, dy in [(0,1),(1,0),(0,-1),(-1,0)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < size and 0 <= ny < size and (nx, ny) not in obstacles and (nx, ny) not in visited:
                visited.add((nx, ny))
                q.append(((nx, ny), path + [(nx, ny)]))
    return None


# ------------------------------
# Q-Learning Agent
# ------------------------------
class QAgent:
    def __init__(self, n_states, n_actions, alpha=0.15, gamma=0.99,
                 epsilon=1.0, epsilon_decay=0.995, min_epsilon=0.1, seed=None):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.rng = random.Random(seed)
        self.Q = np.zeros((n_states, n_actions), dtype=float)

    def choose_action(self, state, epsilon_override=None):
        eps = self.epsilon if epsilon_override is None else epsilon_override
        if self.rng.random() < eps:
            return self.rng.randrange(self.n_actions)
        best = np.flatnonzero(self.Q[state] == self.Q[state].max())
        return int(self.rng.choice(best))

    def update(self, s, a, r, s2):
        best_next = np.max(self.Q[s2])
        self.Q[s, a] += self.alpha * (r + self.gamma * best_next - self.Q[s, a])

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)


# ------------------------------
# Level training and simulation with GUI
# ------------------------------
def run_simulation():
    GRID_SIZE = 8
    MAX_LEVELS = 8
    EPISODES_PER_LEVEL = 300
    MAX_STEPS = 100
    DEMO_DELAY = 0.3

    random_seed = 42

    agent = QAgent(n_states=GRID_SIZE*GRID_SIZE, n_actions=4,
                   alpha=0.15, gamma=0.99,
                   epsilon=1.0, epsilon_decay=0.995, min_epsilon=0.1,
                   seed=random_seed)

    episode_logs = []

    fig = plt.figure(figsize=(18, 6))
    ax_grid = plt.subplot2grid((1, 3), (0, 0))
    ax_table = plt.subplot2grid((1, 3), (0, 1))
    ax_train = plt.subplot2grid((1, 3), (0, 2))

    for level in range(1, MAX_LEVELS + 1):
        obs_count = min(level * 4, GRID_SIZE * GRID_SIZE - 4)
        env = GridWorld(size=GRID_SIZE, n_obstacles=obs_count, seed=random_seed + level)
        print(f"Level {level}, Obstacles: {obs_count}")

        # Train agent for level
        for ep in range(EPISODES_PER_LEVEL):
            s = env.reset()
            done = False
            total_reward = 0
            steps = 0
            while not done and steps < MAX_STEPS:
                a = agent.choose_action(s)
                s2, r, done = env.step(a)
                agent.update(s, a, r, s2)
                s = s2
                total_reward += r
                steps += 1
            agent.decay_epsilon()
            episode_logs.append({
                "Level": level,
                "Episode": ep+1,
                "Steps": steps,
                "TotalReward": round(total_reward, 2),
                "Epsilon": round(agent.epsilon, 3),
                "GoalReached": int(env.agent_pos == env.goal)
            })

        # Demo run: move from start to goal with greedy policy, show animation
        s = env.reset()
        env.path = [env.agent_pos]
        done = False
        step = 0
        while not done and step < MAX_STEPS:
            a = agent.choose_action(s, epsilon_override=0.0)
            s2, _, done = env.step(a)
            s = s2
            step += 1

            # Render each step
            env.render(ax_grid, show_path=True)
            ax_grid.set_title(f"Level {level} Simulation")
            # Render updated table (last 15 logs)
            disp_df = pd.DataFrame(episode_logs).tail(15)
            ax_table.clear()
            ax_table.axis('off')
            ax_table.set_title("Episode Data (Last 15)")
            tbl = ax_table.table(cellText=disp_df.values,
                                 colLabels=disp_df.columns,
                                 loc='center', cellLoc='center')
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(10)
            tbl.scale(1.1, 1.1)

            # Render training progress plot
            train_df = pd.DataFrame(episode_logs)
            train_df['SmoothedReward'] = train_df['TotalReward'].rolling(window=10, min_periods=1).mean()
            train_df['SuccessRate'] = train_df['GoalReached'].rolling(window=10, min_periods=1).mean() * 100
            train_df['EpsilonPerc'] = train_df['Epsilon'] * 100

            ax_train.clear()
            ax_train.plot(train_df["Episode"] + (train_df["Level"]-1)*EPISODES_PER_LEVEL,
                          train_df["TotalReward"], label="Episode Reward", color='skyblue', linewidth=1)
            ax_train.plot(train_df["Episode"] + (train_df["Level"]-1)*EPISODES_PER_LEVEL,
                          train_df["SmoothedReward"], label="Smoothed Reward", color='blue', linewidth=2)
            ax_train.plot(train_df["Episode"] + (train_df["Level"]-1)*EPISODES_PER_LEVEL,
                          train_df["SuccessRate"], label="Success Rate (%)", color='green', linewidth=2)
            ax_train.plot(train_df["Episode"] + (train_df["Level"]-1)*EPISODES_PER_LEVEL,
                          train_df["EpsilonPerc"], label="Epsilon × 100", color='red',
                          linewidth=2, linestyle='dashed')
            ax_train.set_title("Training Progress")
            ax_train.set_xlabel("Episode Number")
            ax_train.set_ylabel("Value")
            ax_train.legend()
            ax_train.grid(True)

            plt.pause(DEMO_DELAY)

        # After level animation, short pause
        time.sleep(1)

    # Save logs at end
    if not os.path.exists("logs"):
        os.makedirs("logs")
    pd.DataFrame(episode_logs).to_csv("logs/episode_records.csv", index=False)
    np.savetxt("logs/q_table.csv", agent.Q, delimiter=",")

    print("Simulation complete. Logs saved in ./logs/")
    plt.show()

if __name__ == "__main__":
    run_simulation()
