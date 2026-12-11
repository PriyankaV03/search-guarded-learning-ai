import time
import gymnasium as gym
import highway_env
import pandas as pd
import os

# ----------------------- policies -------------------------
def idle_policy(env, obs):
    return 1

def faster_policy(env, obs):
    return 3

def random_policy(env, obs):
    return env.action_space.sample()


# --------------------- run one episode ---------------------

def run_episode(env, policy, seed):
    observation, info = env.reset(seed = seed)
    env.action_space.seed(seed)

    terminated = False
    truncated = False
    steps = 0
    total_reward = 0.0
    speeds = []
    decision_times = []

    while not (terminated or truncated):
        start = time.perf_counter()
        action = policy(env, observation)
   
        decision_times.append(time.perf_counter() - start)

        observation, reward, terminated, truncated, info = env.step(action)

        steps += 1
        total_reward += reward
        speeds.append(info["speed"])

    return {
        'seed': seed,
        'steps': steps,
        'crashed': info["crashed"], 
        'total_reward': float(total_reward), 
        'avg_speed': sum(speeds) / len(speeds), 
        'distance': sum(speeds), 
        'avg_decision_time': sum(decision_times) / len(decision_times) 
        }

def evaluate(policy, policy_name, n_episodes = 100, seed_start = 1000):
    env = gym.make('highway-v0')
    results = []

    for i in range(n_episodes):
        results.append(run_episode(env, policy, seed = seed_start + i))
    env.close()

    df = pd.DataFrame(results)
    # print(df.head())    # first 5 rows
    # print(df['steps'].mean())   # average of one column
    # print(df['crashed'].mean()) # True/False → crash rate (True counts as 1)
    df['policy'] = policy_name

    return df

def summarize(df):
    return {
        'policy':  df['policy'].iloc[0],          # the policy name
        'crash_rate': df['crashed'].mean(),    # share of episodes that crashed
        'mean_steps': df['steps'].mean(),         # average steps
        'mean_distance':  df['distance'].mean(),      # average distance
        'mean_speed': df['avg_speed'].mean(),       # average speed
        'mean_total_reward':  df['total_reward'].mean(),      # average total_reward
        'mean_decision_time_ms': df['avg_decision_time'].mean() * 1000       # average decision time in ms
    }
        
if __name__ == "__main__":
    # env = gym.make("highway-v0")      # no render_mode → runs much faster
    # for name, policy in [('IDLE', idle_policy), ('FASTER', faster_policy), ('RANDOM', random_policy)]:
    #     result = run_episode(env, policy, seed=0)
    #     print(name, result['steps'], result['crashed'])
    # env.close()

    
    os.makedirs('results', exist_ok=True)

    # Test block for 5 episodes
    # df = evaluate(idle_policy, "IDLE", n_episodes=5)
    # print(df)
    # print(summarize(df))
    # df.to_csv("results/idle.csv", index=False)

    policies = [('IDLE', idle_policy), ('FASTER', faster_policy), ('RANDOM', random_policy)]
    summaries = []

    for name, policy in policies:
        print(f"Running {name}.....")
        df = evaluate(policy, name, n_episodes=100)
        df.to_csv(f"results/{name.lower()}.csv", index=False)
        summaries.append(summarize(df))

    summary_df = pd.DataFrame(summaries)
    print(summary_df.round(3))
    summary_df.to_csv("results/baseline_summary.csv", index=False)