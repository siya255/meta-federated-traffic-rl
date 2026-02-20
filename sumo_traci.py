import traci
import sumolib
import random
import numpy as np
import time
import subprocess

# Define file paths to network and route files
network_file = "/home/jetson/Desktop/22BCE1527_22BCE1607/Traffic-Light-Management-system-using-RL/maps/network2.net.xml"
route_file = "/home/jetson/Desktop/22BCE1527_22BCE1607/Traffic-Light-Management-system-using-RL/maps/routes2.rou.xml"
tripinfo_file = "/home/jetson/Desktop/22BCE1527_22BCE1607/Traffic-Light-Management-system-using-RL/maps/trips.trips.xml"

# Initialize the TraCI connection

SUMO_CMD = ["sumo-gui", "-n", network_file, "-r", route_file, "--tripinfo-output", tripinfo_file]
traci.start(SUMO_CMD)  # Start SUMO-GUI directly

# time.sleep(2)  # Allow SUMO to start
# traci.start(["localhost", "8813"])  # Connect TraCI to SUMO on port 8813


# Define the maximum simulation time (in seconds)
simulation_time = 300

# Example: placeholder RL agent (replace with your actual RL code)
def choose_traffic_light_action(state):
    # Dummy RL logic: Randomly choose between three actions (green, yellow, red phases)
    return random.choice([0, 1, 2])  # Assuming 0 = green, 1 = yellow, 2 = red

def get_current_state():
    # Define the lanes for the gneJ2 intersection
    lanes = [
        ":gneJ2_0_0", ":gneJ2_1_0", ":gneJ2_2_0", ":gneJ2_12_0", ":gneJ2_3_0", ":gneJ2_4_0", ":gneJ2_5_0",
        ":gneJ2_13_0", ":gneJ2_6_0", ":gneJ2_7_0", ":gneJ2_8_0", ":gneJ2_14_0", ":gneJ2_9_0", ":gneJ2_10_0",
        ":gneJ2_11_0", ":gneJ2_15_0"
    ]
    # Get the number of vehicles in each lane and return the state as a tuple
    state = tuple(int(traci.lane.getLastStepVehicleNumber(lane)) for lane in lanes)
    return state

def set_traffic_light_phase(action):
    # Define the traffic light phases for gneJ2
    phases = [
        "GGgrrrGGgrrr",  # Green for main road
        "yyyrrryyyrrr",  # Yellow transition
        "rrrGGgrrrGGg",  # Green for cross road
        "rrryyyrrryyy"   # Yellow transition
    ]
    
    if action in range(len(phases)):  
        traci.trafficlight.setRedYellowGreenState(TL_ID, phases[action])

# Run the simulation
while traci.simulation.getTime() < simulation_time:
    # Get the current state from the simulation (number of waiting vehicles, etc.)
    state = get_current_state()

    # Use the RL agent to decide the traffic light action based on the state
    action = choose_traffic_light_action(state)

    # Set the traffic light phase based on the action taken by the RL agent
    set_traffic_light_phase(action)

    # Move the simulation forward by one time step
    traci.simulationStep()

# Close the TraCI connection
traci.close()
