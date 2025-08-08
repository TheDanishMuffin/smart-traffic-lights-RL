import os
from stable_baselines3 import PPO
from sumo_rl_env import SumoTrafficEnv

sumo_cfg_file = "sumo_files/sef.sumocfg"
csv_file_list = ["data/500.csv", "data/1000.csv", "data/2000.csv"]
models_dir = "models/PPO" #Save model here

valid_routes = [
    ("E7", "-E8.47"), ("E7", "E7.72"), ("E7", "E8.46"),
    ("E8", "E7.72"), ("E8", "E8.46"), ("E8", "-E7.79"),
    ("-E8", "-E7.79"), ("-E8", "E7.72"), ("-E8", "-E8.47"),
    ("-E7", "-E8.47"), ("-E7", "-E7.79"), ("-E7", "E8.46"),
]

env = SumoTrafficEnv(sumo_cfg_file=sumo_cfg_file,
                     csv_file_list=csv_file_list,
                     valid_routes=valid_routes)

model_path = f"{models_dir}/ppo_traffic_model_v2.zip"

# Load existing model
if os.path.exists(model_path):
    model = PPO.load(model_path, env=env, verbose=1, tensorboard_log="./ppo_traffic_logs_v2.zip")
    print(f"Loaded model from {model_path}")
else:
    print(f"Model not found at {model_path}, ensure the path is correct.")
    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./ppo_traffic_logs_v2.zip")
    print("Created a new model.")

# Continue training
model.learn(total_timesteps=10000, reset_num_timesteps=False)

model.save(f"{models_dir}/ppo_traffic_model_v2_continued.zip")

env.close()
