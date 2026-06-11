# =====================================================
# State-based Lane Keeping (Off-Road) with SB3 (PPO)
# =====================================================

import gym
import numpy as np
from gym import spaces

import matplotlib
matplotlib.use("Agg")  # headless-safe for RPi5
import matplotlib.pyplot as plt

from stable_baselines3 import PPO


# =====================================================
# 1. Lane-Keeping Environment (Off-Road Simulation)
# =====================================================
class OffRoadLaneKeepingEnv(gym.Env):
    """
    State-based lane keeping with off-road simulation.
    State vector: [lateral_error, heading_error, lateral_velocity, yaw_rate, lane_offset]
    Action: steering angle [-0.5 rad, 0.5 rad]
    """
    def __init__(self):
        super().__init__()

        self.dt = 0.1  # time step (s)
        self.max_steps = 300

        # Vehicle parameters
        self.v = 8.0  # longitudinal speed (m/s)
        self.L = 2.5  # wheelbase (m)

        # Observation: lateral_error, heading_error, lateral_velocity, yaw_rate, lane_offset
        self.observation_space = spaces.Box(
            low=np.array([-np.inf, -np.pi, -np.inf, -np.inf, -5.0]),
            high=np.array([np.inf, np.pi, np.inf, np.inf, 5.0]),
            dtype=np.float32
        )

        # Action: steering angle delta
        self.action_space = spaces.Box(
            low=np.array([-0.5]),
            high=np.array([0.5]),
            dtype=np.float32
        )

        self.reset()

    def reset(self):
        # Initial state
        self.lateral_error = 0.2 * np.random.randn()
        self.heading_error = 0.1 * np.random.randn()
        self.lateral_velocity = 0.0
        self.yaw_rate = 0.0
        self.step_count = 0

        # Off-road lane offset: simulate curves and roughness
        t = np.linspace(0, 2*np.pi, self.max_steps)
        self.lane_offset = 1.5 * np.sin(0.3*t) + 0.5 * np.random.randn(self.max_steps)

        return self._get_obs()

    def step(self, action):
        delta = float(np.clip(action[0], -0.5, 0.5))

        # Simple bicycle lateral dynamics
        self.lateral_error += (self.v * np.sin(self.heading_error) + self.lateral_velocity) * self.dt
        self.heading_error += self.yaw_rate * self.dt
        self.lateral_velocity += -0.1 * self.lateral_velocity * self.dt + 0.1 * self.v * delta * self.dt
        self.yaw_rate += 0.1 * delta * self.dt - 0.05 * self.yaw_rate * self.dt

        # Add lane offset disturbance
        lane_disturbance = self.lane_offset[self.step_count]
        self.lateral_error += lane_disturbance * 0.05  # small effect per step

        # Reward: keep lateral_error and heading_error small, penalize large steering
        reward = - (self.lateral_error**2 + 0.5*self.heading_error**2 + 0.1*delta**2)

        self.step_count += 1
        done = self.step_count >= self.max_steps

        return self._get_obs(), reward, done, {}

    def _get_obs(self):
        idx = min(self.step_count, self.max_steps - 1)
        return np.array([
            self.lateral_error,
            self.heading_error,
            self.lateral_velocity,
            self.yaw_rate,
            self.lane_offset[idx]
        ], dtype=np.float32)


# =====================================================
# 2. Train PPO
# =====================================================
def train():
    env = OffRoadLaneKeepingEnv()

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        gamma=0.99,
        n_steps=256,
        batch_size=64,
        verbose=1
    )

    model.learn(total_timesteps=80_000)
    model.save("ppo_offroad_lane_keeping")

    return env, model


# =====================================================
# 3. Evaluate and Save Figure
# =====================================================
def evaluate(env, model, filename="offroad_lane_keeping.png"):
    obs = env.reset()
    lateral_log, heading_log, action_log, offset_log = [], [], [], []

    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _ = env.step(action)

        lateral_log.append(obs[0])
        heading_log.append(obs[1])
        action_log.append(action[0])
        offset_log.append(obs[4])

    plt.figure(figsize=(10, 5))
    plt.plot(lateral_log, label="Lateral Error (m)")
    plt.plot(heading_log, label="Heading Error (rad)")
    plt.plot(action_log, label="Steering Angle (rad)")
    plt.plot(offset_log, linestyle="--", alpha=0.5, label="Lane Offset (m)")
    plt.xlabel("Time step")
    plt.ylabel("Value")
    plt.title("Off-Road State-based Lane Keeping (RL)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()

    print(f"Saved {filename}")


# =====================================================
# 4. Main
# =====================================================
if __name__ == "__main__":
    env, model = train()
    evaluate(env, model)
