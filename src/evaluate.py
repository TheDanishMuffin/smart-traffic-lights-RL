import random
import traci
from stable_baselines3 import PPO
from sumo_rl_env import SumoTrafficEnv
import numpy as np
from sumo_rl_env import generate_random_rou

# Paths to your SUMO config and route file
sumo_cfg_file = "sumo_files/sef.sumocfg"
csv_file_list = ["data/500.csv", "data/1000.csv", "data/2000.csv"]
models_dir = "models/PPO" #Save model here


valid_routes = [
    ("E7", "-E8.47"), ("E7", "E7.72"), ("E7", "E8.46"),
    ("E8", "E7.72"), ("E8", "E8.46"), ("E8", "-E7.79"),
    ("-E8", "-E7.79"), ("-E8", "E7.72"), ("-E8", "-E8.47"),
    ("-E7", "-E8.47"), ("-E7", "-E7.79"), ("-E7", "E8.46"),
]

print(f"Valid routes: {valid_routes}")

generate_random_rou(route_file, num_vehicles=100, max_depart=3600, valid_routes=valid_routes)

env = SumoTrafficEnv(sumo_cfg_file=sumo_cfg_file, csv_file_list=csv_file_list, valid_routes=valid_routes)

model = PPO.load("ppo_traffic_model_v2.zip")

num_test_episodes = 5  # Number of test episodes
max_steps_per_episode = 3600  # Simulation steps per episode

metrics_agent = {"waiting_time": [], "emissions": []}
metrics_baseline = {"waiting_time": [], "emissions": []}

def run_episode(env, model=None, baseline=False):
    """
    Runs a single episode.
    - If `model` is provided, the agent controls the lights.
    - If `baseline=True`, use fixed light timings.
    """
    state, _ = env.reset()
    total_waiting_time, total_emissions = 0, 0

    for step in range(max_steps_per_episode):
        if baseline:

            action = 1
        else:

            action, _ = model.predict(state, deterministic=True)


        state, reward, done, _, _ = env.step(action)


        step_data = env.data[env.data["Step"] == env.step_count]
        total_waiting_time += step_data["Cumulative Waiting Time"].sum()
        total_emissions += step_data["CO2 Emissions"].sum()

        if done:
            break

    return total_waiting_time, total_emissions

for episode in range(num_test_episodes):
    print(f"Running episode {episode + 1}/{num_test_episodes} for agent")
    agent_waiting, agent_emissions = run_episode(env, model=model, baseline=False)
    metrics_agent["waiting_time"].append(agent_waiting)
    metrics_agent["emissions"].append(agent_emissions)

    print(f"Running episode {episode + 1}/{num_test_episodes} for baseline")
    baseline_waiting, baseline_emissions = run_episode(env, model=None, baseline=True)
    metrics_baseline["waiting_time"].append(baseline_waiting)
    metrics_baseline["emissions"].append(baseline_emissions)

env.close()

print("Agent Metrics:")
print(f"Avg Waiting Time: {np.mean(metrics_agent['waiting_time'])}")
print(f"Avg CO2 Emissions: {np.mean(metrics_agent['emissions'])}")

print("Baseline Metrics:")
print(f"Avg Waiting Time: {np.mean(metrics_baseline['waiting_time'])}")
print(f"Avg CO2 Emissions: {np.mean(metrics_baseline['emissions'])}")
