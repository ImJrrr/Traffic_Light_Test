import os
import pandas as pd
# Import the shared evaluation base that everyone in the group uses
from shared_env import SEEDS, evaluate_policy_metrics, print_final_summary, get_results_dir

ALGO_NAME = "Fixed_Time_Baseline"

def run_baseline():
    all_seed_results = []
    
    print(f"\n--- Running {ALGO_NAME} (No neural network training needed) ---")
    
    # Loop through evaluation configuration seeds (Fixed-Time has no training stage)
    for seed in SEEDS:
        # A simple stateful counter to keep track of steps inside the inner function
        step_counter = [0]
        
        # This baseline controller does not observe traffic conditions; 
        # it just blindly cycles the lights every 30 seconds.
        def fixed_time_logic(raw_obs):
            # Since delta_time is 5s, forcing a switch every 6 steps yields a 30s phase.
            # Cycles blindly through Phase 0 -> 1 -> 2 -> 3
            action = (step_counter[0] // 6) % 4
            step_counter[0] += 1
            return int(action)

        # Evaluate using the shared standardized evaluation procedure
        metrics = evaluate_policy_metrics(fixed_time_logic, algo_name=ALGO_NAME, seed=seed)
        all_seed_results.append(metrics)
        print(f"Evaluation config {seed} -> Wait Time: {metrics['mean_waiting_time']:.2f}s | Queue: {metrics['mean_queue_length']:.2f}")

    # Ensure the results directory exists
    results_dir = get_results_dir(ALGO_NAME)
    
    # Save the consolidated scores into the standardized algorithm folder.
    df = pd.DataFrame(all_seed_results)
    df.to_csv(os.path.join(results_dir, "summary.csv"), index=False)
    
    # Print the final evaluation summary
    print_final_summary(df, ALGO_NAME)

if __name__ == "__main__":
    run_baseline()