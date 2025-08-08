import traci
import random
import pandas as pd
import numpy as np
import gymnasium as gym
from gymnasium import spaces


def generate_random_rou(file_name, num_vehicles, max_depart, valid_routes):
    if not valid_routes or len(valid_routes) == 0:
        raise ValueError("No valid routes provided for vehicle generation!")

    print(f"Generating {num_vehicles} vehicles using valid routes...")
    trips = []

    vehicle_types = ["car", "truck", "bus"]
    vehicle_probabilities = [0.7, 0.2, 0.1]  # Adjust these probabilities if needed

    for i in range(num_vehicles):
        depart_time = i * (max_depart / num_vehicles)  # Makes sure departures are evenly spaced

        try:
            from_edge, to_edge = random.choice(valid_routes)
        except IndexError:
            raise ValueError("Invalid valid_routes list; ensure it contains valid (from, to) pairs.")

        # Randomly select vehicle type
        vehicle_type = random.choices(vehicle_types, vehicle_probabilities)[0]

        # Add trip to list
        trips.append((i, depart_time, from_edge, to_edge, vehicle_type))

    # Sort trips by departure time
    trips.sort(key=lambda x: x[1])

    # Write the routes file
    with open(file_name, 'w') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" ')
        f.write('xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">\n\n')

        # Define vehicle types
        f.write('    <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5.0" minGap="2.5" maxSpeed="30" color="1,1,0"/>\n')
        f.write('    <vType id="truck" accel="1.0" decel="2.5" sigma="0.5" length="12.0" minGap="3.0" maxSpeed="20" color="0,0,1"/>\n')
        f.write('    <vType id="bus" accel="1.2" decel="2.5" sigma="0.5" length="15.0" minGap="3.0" maxSpeed="25" color="0,1,0"/>\n\n')

        for trip in trips:
            f.write(f'    <trip id="veh_{trip[0]}" depart="{trip[1]}" from="{trip[2]}" to="{trip[3]}" type="{trip[4]}"/>\n')

        f.write('</routes>\n')

    print(f"Routes file '{file_name}' generated with {len(trips)} trips.")


class SumoTrafficEnv(gym.Env):
    def __init__(self, sumo_cfg_file, csv_file_list, max_steps=3600, valid_routes=None):
        super(SumoTrafficEnv, self).__init__()

        self.sumo_cfg_file = sumo_cfg_file
        self.csv_file_list = csv_file_list
        self.max_steps = max_steps
        self.valid_routes = valid_routes
        self.step_count = 0
        self.data = None

        self.dynamic_route_file = "dynamic_routes.rou.xml"

        self.action_space = spaces.Discrete(5)  # Action space to control traffic light phases
        self.observation_space = spaces.Box(low=0, high=1, shape=(5,), dtype=np.float32)  # Observation space (5 values)

        self.state = None
        self.done = False

    def reset(self, seed=None, options=None):
        if traci.isLoaded():
            traci.close()

        if options is None:
            options = {}

        # Check valid_routes
        if not self.valid_routes:
            raise ValueError("valid_routes cannot be None or empty")

        # Generate a new random .rou.xml file
        generate_random_rou(
            file_name=self.dynamic_route_file,
            num_vehicles=500,
            max_depart=800,
            valid_routes=self.valid_routes
        )

        # Start SUMO with the newly generated route file
        traci.start(["sumo", "-c", self.sumo_cfg_file, "--route-files", self.dynamic_route_file, "--time-to-teleport", "1000"])
        # traci.start(
        #     ["sumo-gui", "-c", self.sumo_cfg_file, "--route-files", self.dynamic_route_file, "--time-to-teleport",
        #      "1000"])

        # Seed random generators
        if seed is not None:
            self.np_random, seed = gym.utils.seeding.np_random(seed)
            np.random.seed(seed)
            random.seed(seed)

        # Load random CSV
        selected_csv = np.random.choice(self.csv_file_list)
        self.data = pd.read_csv(selected_csv)

        self.step_count = 0
        self.done = False
        self.state = self._get_state(self.step_count).astype(np.float32)

        return self.state, {}

    def _get_state(self, step_count):
        step_data = self.data[self.data['Step'] == step_count]
        current_phase = traci.trafficlight.getPhase("clusterJ19_J20_J23_J25_#4more")

        total_queue_length = step_data['Queue Length'].sum()
        total_waiting_time = step_data['Cumulative Waiting Time'].sum()
        average_speed = step_data['Average Speed'].mean()
        total_emissions = step_data['CO2 Emissions'].sum()

        if np.isnan(average_speed):
            average_speed = 0

        # Normalization factors (adjust based on dataset range)
        max_queue_length = 400
        max_waiting_time = 2000
        max_emissions = 100000
        max_speed = 15.0

        normalized_queue = total_queue_length / max_queue_length
        normalized_waiting = total_waiting_time / max_waiting_time
        normalized_speed = average_speed / max_speed
        normalized_emissions = total_emissions / max_emissions
        normalized_phase = current_phase / 3

        # Return the state array
        state = np.array([
            normalized_queue,
            normalized_waiting,
            normalized_speed,
            normalized_emissions,
            normalized_phase
        ])
        state = np.maximum(state, 0)  # Ensure no negative values

        print(
            f"State: Queue={normalized_queue:.2f}, Waiting={normalized_waiting:.2f}, "
            f"Speed={normalized_speed:.2f}, Emissions={normalized_emissions:.2f}, Phase={normalized_phase:.2f}"
        )
        return state

    def step(self, action):
        # Traffic light phases: action 0-4 for controlling light durations
        if action == 0:
            phase_duration = 10
        elif action == 1:
            phase_duration = 20
        elif action == 2:
            phase_duration = 30
        elif action == 3:
            phase_duration = 15
        elif action == 4:
            phase_duration = 25
        else:
            raise ValueError("Invalid action!")

        self._simulate_phase(phase_duration)

        self.step_count += 1
        if self.step_count >= self.max_steps:
            self.done = True
            return self.state, 0, self.done, False, {}

        self.state = self._get_state(self.step_count)
        reward = self._calculate_reward()

        return self.state.astype(np.float32), reward, self.done, False, {}

    def _calculate_reward(self):
        step_data = self.data[self.data['Step'] == self.step_count]
        co2_emissions = step_data['CO2 Emissions'].sum()
        waiting_time = step_data['Cumulative Waiting Time'].sum()
        queue_length = step_data['Queue Length'].sum()

        # Normalization factors
        max_co2 = 100000
        max_waiting_time = 2000
        max_queue_length = 400

        normalized_co2 = co2_emissions / max_co2
        normalized_waiting_time = waiting_time / max_waiting_time
        normalized_queue_length = queue_length / max_queue_length

        # Reward formula (minimizing waiting time, emissions, and queue length)
        reward = - (0.4 * normalized_waiting_time + 0.3 * normalized_co2 + 0.3 * normalized_queue_length)

        # Bonus for smooth traffic flow (low queue length)
        if normalized_queue_length < 0.1:
            reward += 0.2

        # Penalties for extreme conditions (high CO2 or waiting times)
        if normalized_co2 > 0.8 or normalized_waiting_time > 0.8:
            reward -= 0.2

        return reward

    def _simulate_phase(self, duration):
        traci.trafficlight.setPhaseDuration("clusterJ19_J20_J23_J25_#4more", duration)
        traci.simulationStep()

    def close(self):
        traci.close()
