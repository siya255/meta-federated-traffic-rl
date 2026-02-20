import os
import random
import numpy as np
import pickle
import gymnasium as gym
from sumo_env import SumoEnvironment
import matplotlib.pyplot as plt

BASE_DIR = "/home/jetson/Desktop/22BCE1527_22BCE1607/Traffic-Light-Management-system-using-RL"
MAPS_DIR = os.path.join(BASE_DIR, "maps")
SUMO_NET_PATH = os.path.join(MAPS_DIR, "network2.net.xml")
SUMO_ROUTE_PATH = os.path.join(MAPS_DIR, "routes2.rou.xml")
Q_TABLE_PATH = os.path.join(BASE_DIR, "q_table.pkl")

class Agent:
    def __init__(self, agent_id, gamma, epsilon, lr, input_dims, batch_size, n_actions, epsilon_min=0.01, epsilon_decay=0.995, max_memory_size=10000):
        self.agent_id = agent_id
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.lr = lr
        self.batch_size = batch_size
        self.n_actions = n_actions
        self.max_memory_size = max_memory_size
        self.memory = []
        self.q_table = self.load_q_table()
        self.input_dims = input_dims

    def choose_action(self, state):
        _, local_state = state
        state_tuple = tuple(local_state.tolist())
        if state_tuple not in self.q_table:
            self.q_table[state_tuple] = np.zeros(self.n_actions)
        if np.random.random() > self.epsilon:
            return int(np.argmax(self.q_table[state_tuple]))
        else:
            return int(np.random.choice(self.n_actions))

    def store_transition(self, state, action, reward, new_state, done):
        _, local_state = state
        _, new_local_state = new_state
        self.memory.append((tuple(local_state.tolist()), action, reward, tuple(new_local_state.tolist()), done))
        if len(self.memory) > self.max_memory_size:
            self.memory.pop(0)

    def learn(self):
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        for state, action, reward, new_state, done in batch:
            if state not in self.q_table:
                self.q_table[state] = np.zeros(self.n_actions)
            if new_state not in self.q_table:
                self.q_table[new_state] = np.zeros(self.n_actions)
            target = reward if done else reward + self.gamma * np.max(self.q_table[new_state])
            self.q_table[state][action] += self.lr * (target - self.q_table[state][action])
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def meta_adapt(self, adapt_steps=10):
        for _ in range(adapt_steps):
            self.learn()

    def get_q_table(self):
        return self.q_table

    def set_q_table(self, new_q_table):
        self.q_table = new_q_table.copy()

    def save_q_table(self):
        with open(Q_TABLE_PATH.replace(".pkl", f"_{self.agent_id}.pkl"), "wb") as f:
            pickle.dump(self.q_table, f)

    # Robust load_q_table to avoid numpy._core error
    def load_q_table(self):
        path = Q_TABLE_PATH.replace(".pkl", f"_{self.agent_id}.pkl")
        # If file exists but is incompatible, ignore it
        if os.path.exists(path) and os.path.getsize(path) > 0:
            try:
                with open(path, "rb") as f:
                    return pickle.load(f)
            except ModuleNotFoundError:
                print(f"Agent {self.agent_id}: Old Q-table incompatible. Starting fresh.")
            except Exception as e:
                print(f"Agent {self.agent_id}: Error loading Q-table ({e}). Starting fresh.")
        else:
            print(f"Agent {self.agent_id}: Q-table not found or empty. Starting fresh.")

        # Return a new Q-table
        return {}  # Or self.initialize_q_table() if you have a method to create it


def average_q_tables(q_tables):
    all_keys = set().union(*[q.keys() for q in q_tables])
    avg_q_table = {}
    for key in all_keys:
        valid_vals = [q[key] for q in q_tables if key in q]
        avg_q_table[key] = np.mean(valid_vals, axis=0)
    return avg_q_table

def meta_federated_train(num_agents=4, global_rounds=10, local_epochs=2, steps_per_epoch=950, meta_adapt_steps=5):
    env = SumoEnvironment(SUMO_NET_PATH, SUMO_ROUTE_PATH, num_agents=num_agents, gui=True)
    num_agents = len(env.junction_ids)

    agents = [Agent(agent_id=i, gamma=0.99, epsilon=1.0, lr=0.3, input_dims=4,
                    batch_size=64, n_actions=4, epsilon_decay=0.998) for i in range(num_agents)]

    reward_history = []
    metrics_history = []

    for round_num in range(global_rounds):
        print(f"\n--- Global Round {round_num + 1}/{global_rounds} ---")
        round_rewards = np.zeros(num_agents)

        for epoch in range(local_epochs):
            global_state, per_agent_states = env.reset()
            epoch_rewards = [0] * num_agents
            steps = 0

            while steps < steps_per_epoch:
                actions = [agents[i].choose_action((None, per_agent_states[env.junction_ids[i]])) for i in range(num_agents)]
                (new_global_state, new_per_agent_states), reward, done, info = env.step(actions)

                per_agent_rewards = info.get("per_agent_rewards", [0] * num_agents)
                for i in range(num_agents):
                    agents[i].store_transition(
                        (None, per_agent_states[env.junction_ids[i]]),
                        actions[i],
                        per_agent_rewards[i],
                        (None, new_per_agent_states[env.junction_ids[i]]),
                        done
                    )
                    epoch_rewards[i] += per_agent_rewards[i]

                per_agent_states = new_per_agent_states
                steps += 1
                if done:
                    break

            for agent in agents:
                agent.learn()

            round_rewards += np.array(epoch_rewards)

        q_tables = [a.get_q_table() for a in agents]
        global_q_table = average_q_tables(q_tables)

        for agent in agents:
            agent.set_q_table(global_q_table)
            agent.meta_adapt(adapt_steps=meta_adapt_steps)
            agent.save_q_table()

        reward_history.append(round_rewards)
        round_metrics = env.get_metrics()
        metrics_history.append(round_metrics)

        print(f"Average reward this round: {np.mean(round_rewards):.4f}")
        print(f"Metrics for Round {round_num + 1}: {round_metrics}")

    env.close()

    plt.figure(figsize=(10,5))
    plt.plot(range(1, len(reward_history)+1), [np.mean(r) for r in reward_history])
    plt.xlabel("Global Round")
    plt.ylabel("Average Reward")
    plt.title("Meta Federated Q-Learning Reward Convergence")
    plt.grid(True)
    plt.show()

    return reward_history, metrics_history

if __name__ == "__main__":
    meta_federated_train(num_agents=4, global_rounds=3, local_epochs=2, steps_per_epoch=1000, meta_adapt_steps=10)

