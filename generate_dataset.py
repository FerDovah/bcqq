import numpy as np
import tensorflow as tf
import gymnasium as gym
import pickle
import os
import argparse
from config import BASE_PATH, Envs

# Import the classical agent class
from src.quantum.training import QLearningCartpoleClassical

class ReplayBuffer(object):
    def __init__(self, state_dim, max_size=1e6):
        self.max_size = int(max_size)
        self.ptr = 0
        self.size = 0

        self.state = np.zeros((self.max_size, state_dim))
        self.action = np.zeros((self.max_size, 1))
        self.next_state = np.zeros((self.max_size, state_dim))
        self.reward = np.zeros((self.max_size, 1))
        self.not_done = np.zeros((self.max_size, 1))

    def add(self, state, action, next_state, reward, done):
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward
        self.not_done[self.ptr] = 1. - done

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def save(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump({
                'state': self.state[:self.size],
                'action': self.action[:self.size],
                'next_state': self.next_state[:self.size],
                'reward': self.reward[:self.size],
                'not_done': self.not_done[:self.size]
            }, f)

def generate_random_data(env_name, buffer_size=10000):
    env = gym.make(env_name.value)
    state_dim = env.observation_space.shape[0]
    
    replay_buffer = ReplayBuffer(state_dim, max_size=buffer_size)
    
    state, _ = env.reset()
    ep_reward = 0
    episodes = 0
    
    print(f"Generating {buffer_size} samples...")
    
    for t in range(int(buffer_size)):
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        replay_buffer.add(state, action, next_state, reward, float(done))

        state = next_state
        ep_reward += reward

        if done:
            state, _ = env.reset()
            episodes += 1
            if episodes % 10 == 0:
                print(f"Generated {t}/{buffer_size} samples. Last Reward: {ep_reward}")
            ep_reward = 0
    
    # Save
    save_name = f"random_dataset_{env_name.name}_{buffer_size}.pkl"
    print(f"Saving dataset to {save_name}")
    replay_buffer.save("datasets/" + save_name)

def generate_data(model_path, env_name, buffer_size=10000, epsilon=0.1):
    env = gym.make(env_name.value)
    state_dim = env.observation_space.shape[0]
    
    # Define hyperparameters matching the training config to load weights correctly
    # Note: These must match what was used in run_classical.py for the specific model
    hps = {
        'episodes': 1, # dummy
        'batch_size': 64,
        'gamma': 0.99,
        'update_after': 1,
        'update_target_after': 1,
        'epsilon': 0.0,
        'epsilon_schedule': 'fast',
        'epsilon_min': 0.01,
        'epsilon_decay': 0.99,
        'learning_rate': 0.001,
        'n_hidden_layers': 2,
        'hidden_layer_config': [30, 30], # Change this if your trained model used different layers
        'use_negative_rewards': False
    }
    
    # Initialize the teacher agent
    # We use 'dummy' as save_as to avoid overwriting things during init
    teacher = QLearningCartpoleClassical(
        hyperparams=hps,
        env_name=env_name,
        save=False,
        save_as='dummy_loader',
        path=BASE_PATH
    )

    # Load weights
    # Assuming model_path points to '..._model.h5'
    print(f"Loading weights from {model_path}...")
    try:
        teacher.model.load_weights(model_path)
        print("Weights loaded successfully.")
    except Exception as e:
        print(f"Error loading weights: {e}")
        print("Ensure hidden_layer_config in generate_dataset.py matches the trained model.")
        return

    # Create Buffer
    replay_buffer = ReplayBuffer(state_dim, max_size=buffer_size)
    
    state, _ = env.reset()
    ep_reward = 0
    episodes = 0
    
    print(f"Generating {buffer_size} samples...")
    
    for t in range(int(buffer_size)):
        # Select action using teacher
        # We manually use the teacher model to control epsilon cleanly
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            # Prepare state for model
            state_in = np.asarray([state])
            q_vals = teacher.model(state_in)
            action = int(tf.argmax(q_vals[0]).numpy())

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        replay_buffer.add(state, action, next_state, reward, float(done))

        state = next_state
        ep_reward += reward

        if done:
            state, _ = env.reset()
            episodes += 1
            if episodes % 10 == 0:
                print(f"Generated {t}/{buffer_size} samples. Last Reward: {ep_reward}")
            ep_reward = 0

    # Save
    save_name = f"dataset_{env_name.name}_{buffer_size}.pkl"
    print(f"Saving dataset to {save_name}")
    replay_buffer.save("datasets/" + save_name)

if __name__ == "__main__":
    # Example usage:
    # 1. Train a model using run_classical.py first.
    # 2. Locate the .h5 file (e.g., cartpole_classical/params_xxx/YYYY-MM-DD_..._model.h5)
    # 3. Update the path below.
    
    # PLACEHOLDER PATH - Update this to your actual trained model path
    MODEL_PATH = BASE_PATH + "cartpole_classical/params_182/YOUR_MODEL_NAME_model.h5" 
    
    # Ensure you set the path correctly via ArgumentParser if preferred
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=None, help="Path to .h5 model file")
    parser.add_argument("--random", action="store_true", help="Use random actions instead of teacher")
    parser.add_argument("--env", type=str, default="CARTPOLE", help="Environment to generate data for")
    parser.add_argument("--samples", type=int, default=10000, help="Number of samples")
    args = parser.parse_args()

    env = Envs[args.env]
    
    if args.model_path:
        generate_data(args.model_path, env, buffer_size=args.samples)
    elif args.random:
        generate_random_data(env, buffer_size=args.samples)
    else:
        print("Please provide a model path via --model_path or use --random")