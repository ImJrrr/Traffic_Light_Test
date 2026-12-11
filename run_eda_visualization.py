import os
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# STEP 0: USE THE SAME LOCAL NETWORK AND ROUTE FILES AS THE TRAINING SCRIPTS
# ==============================================================================
nets_dir = os.path.join("nets", "2way-single-intersection")
net_file = os.path.join(nets_dir, "single-intersection.net.xml")
route_file = os.path.join(nets_dir, "single-intersection-gen.rou.xml")

if not os.path.exists(net_file):
    raise FileNotFoundError(f"SUMO network file not found: {net_file}")

if not os.path.exists(route_file):
    raise FileNotFoundError(f"SUMO route file not found: {route_file}")

# ==============================================================================
# STEP 1: LOAD THE REAL SUMO ENVIRONMENT (MATCHING REPORT SECTION 3.2)
# ==============================================================================
# Note: With use_gui=True, remember to click the green Play button (▶) in SUMO-GUI.
# Set Delay (ms) to 0 in the top toolbar of SUMO-GUI so the 1-hour run finishes fast!
env = gym.make(
    'sumo-rl-v0',
    net_file=net_file,
    route_file=route_file,
    use_gui=True,
    num_seconds=3600,   # Matches Report: 1-hour (3600s) episode truncation
    delta_time=5,       # Matches Report: Agent makes a decision every 5 seconds
    yellow_time=3,      # Matches the shared training environment
    min_green=5,
    sumo_seed=42        # Reproducible EDA traffic scenario
)

obs, info = env.reset(seed=42)
terminated = False
truncated = False

# Lists to record real-time metrics from SUMO at every 5-second step
time_minutes = []
active_cars = []        # Total vehicles currently inside the road network
stopped_cars = []       # Vehicles halted in queues (speed < 0.1 m/s)
waiting_times = []      # Total accumulated waiting time (seconds) at each step

step_count = 0

print("Simulation ready! Click the green Play button (▶) in the SUMO window to start.")

# ==============================================================================
# STEP 2: RUN A TRADITIONAL 30-SECOND FIXED-TIME TRAFFIC LIGHT
# ==============================================================================
while not terminated and not truncated:
    # Since delta_time = 5s, switching action every 6 steps = 30 seconds per phase.
    fixed_action = (step_count // 6) % 4
    
    # Send action to SUMO and advance simulation by 5 seconds
    obs, reward, terminated, truncated, info = env.step(fixed_action)
    
    # Query total vehicles directly from SUMO's TraCI engine
    total_vehicles_now = env.unwrapped.sumo.vehicle.getIDCount()
    
    # Record real metrics
    current_minute = info['step'] / 60.0
    time_minutes.append(current_minute)
    active_cars.append(total_vehicles_now)
    stopped_cars.append(info['system_total_stopped'])
    waiting_times.append(info['system_total_waiting_time'])
    
    step_count += 1

env.close()

# ==============================================================================
# STEP 3: PRINT BASELINE SUMMARY METRICS (SAVE THESE FOR REPORT SECTION 5.3)
# ==============================================================================
print("\n" + "=" * 55)
print("FIXED-TIME (30s) BASELINE SUMMARY (3600s EPISODE)")
print("=" * 55)
print(f"Average Halted Queue Length : {np.mean(stopped_cars):.2f} vehicles")
print(f"Max Halted Queue Length     : {np.max(stopped_cars)} vehicles")
print(f"Average Step Waiting Time   : {np.mean(waiting_times):.2f} seconds")
print(f"Cumulative Waiting Time Sum : {np.sum(waiting_times):.2f} vehicle-seconds")
print("=" * 55 + "\n")

# ==============================================================================
# STEP 4: PLOT REAL SUMO DATA FOR REPORT SECTION 3.4
# ==============================================================================
plt.figure(figsize=(10, 5))

plt.plot(time_minutes, active_cars, label='Total Vehicles in Network (Demand Load)', 
         color='steelblue', linewidth=2)
plt.plot(time_minutes, stopped_cars, label='Halted Vehicles in Queue (Fixed-Time 30s)', 
         color='firebrick', linewidth=2)

plt.title('SUMO Exploratory Analysis: Traffic Load & Queue Buildup (3600s)', fontsize=13, fontweight='bold')
plt.xlabel('Simulation Time (Minutes)', fontsize=11)
plt.ylabel('Number of Vehicles', fontsize=11)
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(fontsize=10, loc='upper left')
plt.xlim(0, 60)

plt.tight_layout()
plt.savefig('section_3_4_sumo_eda.png', dpi=300)
plt.show()