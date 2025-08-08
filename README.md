# Smart Traffic Light Control using Reinforcement Learning

![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Completed](https://img.shields.io/badge/Completed-Nov_2024-green.svg)

A simulation environment built with SUMO and Python to train a reinforcement learning agent that optimizes traffic light timing to reduce vehicle wait times and CO2 emissions. This project uses a Proximal Policy Optimization (PPO) model from the `stable-baselines3` library.

## Key Features
* **Custom SUMO Environment**: A custom `gymnasium`-compatible environment was developed to interface directly with the running SUMO traffic simulation.
* **Dynamic Traffic Generation**: The environment dynamically generates random vehicle routes for each episode to ensure the agent trains on a variety of traffic scenarios.
* **PPO Reinforcement Learning Agent**: The project implements a PPO agent to learn an optimal policy for controlling traffic light phases.
* **Performance Evaluation**: Includes scripts to rigorously compare the RL agent's performance against a standard fixed-time baseline.

## Technologies Used
* **Simulation**: SUMO (Simulation of Urban MObility)
* **Reinforcement Learning**: `stable-baselines3`, `gymnasium`
* **Data Handling**: `numpy`, `pandas`
* **Core Language**: Python 3.11

## Research Paper
Please visit the [paper on Medium](https://medium.com/@dinesh.babu1408/smart-traffic-lights-with-reinforcement-learning-996d034451ec) to see data and results of the experiment.

## Setup and Installation

Follow these steps to set up the project environment.

**1. Prerequisites:**
* Ensure you have Python 3.11 or later installed.
* This project requires **SUMO**. Please [download and install SUMO](https://www.eclipse.org/sumo/docs/Downloads.php) and ensure it is added to your system's PATH.

**2. Clone the Repository:**
```bash
git clone https://github.com/TheDanishMuffin/smart-traffic-lights-RL.git
```

## License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
