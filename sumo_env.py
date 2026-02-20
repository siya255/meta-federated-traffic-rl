import traci
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pandas as pd
from sumolib.net import readNet


class SumoEnvironment(gym.Env):
    def __init__(self, net_file, route_file, num_agents=1, gui=False):
        super(SumoEnvironment, self).__init__()
        self.net_file = net_file
        self.route_file = route_file
        self.num_agents = num_agents
        self.gui = gui
        self.step_count = 0
        self.vehicle_depart_times = {}  # Track vehicle departure times
        self.vehicle_arrival_times = {}  # Track vehicle arrival times
        self._start_sumo()
        self.junction_ids = traci.trafficlight.getIDList()
        print("Detected Junctions:", self.junction_ids)
        if not self.junction_ids:
            raise ValueError("No junctions (traffic lights) found in the SUMO network!")

        # Build a neighbor map (junctions connected by edges)
        self.neighbor_map = self._build_neighbor_map()

        # Observation space: [local_state (4), neighbor_states (4 * num_neighbors), previous_action (1)]
        max_neighbors = max(len(neighbors) for neighbors in self.neighbor_map.values())
        obs_dim_per_agent = 4 + (4 * max_neighbors) + 1  # Local state + neighbor states + previous action
        self.observation_space = spaces.Box(
            low=0, high=np.inf, shape=(obs_dim_per_agent * len(self.junction_ids),), dtype=np.float32
        )
        self.action_space = spaces.Discrete(4)
        self.previous_phases = {jid: None for jid in self.junction_ids}
        self.previous_actions = {jid: 0 for jid in self.junction_ids}  # Track previous actions

    def save_metrics_to_file(self, filename="sumo_metrics.csv"):
      metrics = self.get_metrics()
      # Flatten per-agent rewards into a dict with junction keys (optional)
      per_agent_rewards_dict = {f"reward_{jid}": r for jid, r in zip(self.junction_ids, self.previous_actions.values())}
      # Combine metrics and rewards for saving
      data = {**metrics, **per_agent_rewards_dict}
      # Append step count for reference
      data["step_count"] = self.step_count
      # Convert to DataFrame with one row
      df = pd.DataFrame([data])
      # Save to CSV (append if file exists)
      try:
          with open(filename, 'x') as f:
              df.to_csv(f, index=False)
      except FileExistsError:
          df.to_csv(filename, mode='a', header=False, index=False)


    def _build_neighbor_map(self):
        neighbor_map = {jid: set() for jid in self.junction_ids}
        edges = traci.edge.getIDList()
        for edge in edges:
            #from_junction = traci.edge.getFromJunction(edge)
            if edge.startswith(":"):
            		continue
            net = readNet(self.net_file)
            edge_obj = net.getEdge(edge)
            from_junction = edge_obj.getFromNode().getID()

            to_junction = edge_obj.getToNode().getID()
            if from_junction in self.junction_ids and to_junction in self.junction_ids:
                neighbor_map[from_junction].add(to_junction)
                neighbor_map[to_junction].add(from_junction)
        return {jid: list(neighbors) for jid, neighbors in neighbor_map.items()}

    def _start_sumo(self):
        sumo_cmd = ["sumo-gui" if self.gui else "sumo", "-n", self.net_file, "-r", self.route_file, "--time-to-teleport", "600"]
        traci.start(sumo_cmd)

    def step(self, action):
        # Log newly departed vehicles with their departure simulation time (in seconds)
        departed_vehicles = traci.simulation.getDepartedIDList()
        current_sim_time = traci.simulation.getCurrentTime() / 1000.0  # Convert ms to s
        for veh_id in departed_vehicles:
            self.vehicle_depart_times[veh_id] = current_sim_time

        tls_ids = traci.trafficlight.getIDList()
        if not tls_ids:
            raise ValueError("No traffic lights found in the SUMO network!")

        if isinstance(action, (list, np.ndarray)):
            action = [int(a) for a in action]
        else:
            action = [int(action)]

        for tls_id, act in zip(tls_ids, action):
            print(f"Setting {tls_id} to phase {act}")
            traci.trafficlight.setPhase(tls_id, act)

        traci.simulationStep()
        print(f"Step {self.step_count}: Vehicles in Network: {traci.vehicle.getIDCount()}")

        # Log vehicles that just arrived with their arrival simulation time
        arrived_vehicles = traci.simulation.getArrivedIDList()
        for veh_id in arrived_vehicles:
            self.vehicle_arrival_times[veh_id] = current_sim_time

        global_obs, per_agent_obs = self._get_observation()
        total_reward, per_agent_rewards = self._compute_reward(action)

        max_waiting_time = max([traci.vehicle.getWaitingTime(veh) for veh in traci.vehicle.getIDList()] or [0])
        deadlock_detected = max_waiting_time > 3600  # 1 hour threshold

        done = traci.simulation.getMinExpectedNumber() == 0 or deadlock_detected
        self.step_count += 1
        if deadlock_detected:
            print(f"Deadlock detected: Max waiting time {max_waiting_time} seconds. Stopping simulation.")

        print(f"Vehicles Remaining: {traci.simulation.getMinExpectedNumber()}, Done: {done}")
        self.save_metrics_to_file()
        return (global_obs, per_agent_obs), total_reward, done, {"per_agent_rewards": per_agent_rewards}

    def reset(self):
        traci.close()
        self._start_sumo()
        self.step_count = 0
        self.vehicle_depart_times.clear()
        self.vehicle_arrival_times.clear()
        self.previous_phases = {jid: None for jid in self.junction_ids}
        self.previous_actions = {jid: 0 for jid in self.junction_ids}
        global_obs, per_agent_obs = self._get_observation()
        return global_obs, per_agent_obs

    def _get_observation(self):
        global_obs = []
        vehicle_list = traci.vehicle.getIDList()
        for junction in self.junction_ids:
            controlled_lanes = traci.trafficlight.getControlledLanes(junction)
            queue_length = np.mean([traci.lane.getLastStepHaltingNumber(lane) for lane in controlled_lanes] or [0])
            waiting_time = np.mean([traci.lane.getWaitingTime(lane) for lane in controlled_lanes] or [0])
            moving_vehicles = sum(
                traci.vehicle.getSpeed(veh_id) > 0.1 and traci.vehicle.getLaneID(veh_id) in controlled_lanes
                for veh_id in vehicle_list)
            moving_speeds = [
                traci.vehicle.getSpeed(veh_id)
                for veh_id in vehicle_list
                if traci.vehicle.getSpeed(veh_id) > 0.1 and traci.vehicle.getLaneID(veh_id) in controlled_lanes
            ]
            avg_speed = np.mean(moving_speeds) if moving_speeds else 0.0
            global_obs.extend([queue_length, waiting_time, moving_vehicles, avg_speed])
        global_state = np.array(global_obs, dtype=np.float32)

        per_agent_states = {}
        max_neighbors = max(len(neighbors) for neighbors in self.neighbor_map.values())
        for idx, junction in enumerate(self.junction_ids):
            local_state = global_state[idx*4:(idx+1)*4]
            neighbor_states = []
            neighbors = self.neighbor_map[junction]
            for neighbor in neighbors:
                neighbor_idx = self.junction_ids.index(neighbor)
                neighbor_state = global_state[neighbor_idx*4:(neighbor_idx+1)*4]
                neighbor_states.extend(neighbor_state)
            while len(neighbor_states) < max_neighbors * 4:
                neighbor_states.append(0.0)
            neighbor_states = np.array(neighbor_states, dtype=np.float32)
            prev_action = np.array([self.previous_actions[junction]], dtype=np.float32)
            agent_obs = np.concatenate([local_state, neighbor_states, prev_action])
            per_agent_states[junction] = agent_obs

        return global_state, per_agent_states

    def _compute_reward(self, action):
        total_reward = 0
        per_agent_rewards = []

        global_waiting_time = sum(traci.lane.getWaitingTime(lane) for lane in traci.lane.getIDList())
        global_arrivals = traci.simulation.getArrivedNumber()
        vehicle_list = traci.vehicle.getIDList()
        global_moving_vehicles = sum(traci.vehicle.getSpeed(veh) > 0.1 for veh in vehicle_list)

        global_reward = (global_arrivals * 2.0) +  (global_waiting_time / 3600.0)

        for idx, junction in enumerate(self.junction_ids):
            controlled_lanes = traci.trafficlight.getControlledLanes(junction)
            queue_length = sum(traci.lane.getLastStepHaltingNumber(lane) for lane in controlled_lanes)
            waiting_time = sum(traci.lane.getWaitingTime(lane) for lane in controlled_lanes)
            moving_vehicles = sum(
                traci.vehicle.getSpeed(veh_id) > 0.1 and traci.vehicle.getLaneID(veh_id) in controlled_lanes
                for veh_id in vehicle_list)
            moving_speeds = [
                traci.vehicle.getSpeed(veh_id)
                for veh_id in vehicle_list
                if traci.vehicle.getSpeed(veh_id) > 0.1 and traci.vehicle.getLaneID(veh_id) in controlled_lanes
            ]
            avg_speed = np.mean(moving_speeds) if moving_speeds else 0.0

            norm_queue = queue_length / 50.0
            norm_waiting = waiting_time / 3600.0

            local_reward = (norm_queue * 0.5) - (norm_waiting * 0.5)
            reward = 0.3 * local_reward + 0.7 * global_reward

            current_phase = action[idx]
            prev_phase = self.previous_phases[junction]
            phase_change_penalty = -0.2 if prev_phase is not None and current_phase != prev_phase else 0
            reward += phase_change_penalty
            self.previous_phases[junction] = current_phase

            per_agent_rewards.append(reward)
            total_reward += reward
            print(f"Junction {junction}: Reward {reward}, Queue {queue_length}, Waiting {waiting_time}, Moving {moving_vehicles}, Speed {avg_speed}")
        return total_reward, per_agent_rewards

    def get_mean_travel_time(self):
        travel_times = []
        for veh_id in self.vehicle_arrival_times:
            if veh_id in self.vehicle_depart_times:
                depart = self.vehicle_depart_times[veh_id]
                arrive = self.vehicle_arrival_times[veh_id]
                travel_times.append(arrive - depart)
        if travel_times:
            return np.mean(travel_times)
        else:
            return 0.0

    def get_metrics(self):
        vehicle_list = traci.vehicle.getIDList()
        moving_speeds = [traci.vehicle.getSpeed(veh) for veh in vehicle_list if traci.vehicle.getSpeed(veh) > 0.1]
        avg_speed = np.mean(moving_speeds) if moving_speeds else 0.0

        total_departed = traci.simulation.getDepartedNumber()
        total_arrived = traci.simulation.getArrivedNumber()
        stopped_vehicles = sum(traci.vehicle.getSpeed(veh) == 0 for veh in vehicle_list)
        total_waiting_time = sum(traci.vehicle.getWaitingTime(veh) for veh in vehicle_list)
        num_vehicles = len(vehicle_list)
        avg_waiting_time = total_waiting_time / num_vehicles if num_vehicles > 0 else 0.0

        lane_ids = traci.lane.getIDList()
        total_queue_length = sum(traci.lane.getLastStepHaltingNumber(lane) for lane in lane_ids)
        avg_queue_length = total_queue_length / len(lane_ids) if lane_ids else 0.0
        lane_occupancy = np.mean([traci.lane.getLastStepOccupancy(lane) for lane in lane_ids] or [0])

        mean_travel_time = self.get_mean_travel_time()

        # Debug output
        print(f"Metrics: total_departed={total_departed}, total_arrived={total_arrived}, stopped={stopped_vehicles}, avg_speed={avg_speed:.2f}")

        return {
            "total_departed": total_departed,
            "total_arrived": total_arrived,
            "stopped_vehicles": stopped_vehicles,
            "waiting_time": avg_waiting_time,
            "lane_occupancy": lane_occupancy,
            "queue_length": avg_queue_length,
            "avg_speed": avg_speed,
            "mean_travel_time": mean_travel_time
        }

    def close(self):
        traci.close()
