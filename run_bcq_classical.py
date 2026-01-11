import numpy as np
import tensorflow as tf
import gymnasium as gym
import pickle
import argparse
import os
from src.bcq.bcq_model import BCQClassical
from config import Envs

class ReplayBufferBCQ:
    def __init__(self, filename):
        with open(filename, 'rb') as f:
            data = pickle.load(f)
            
        self.state = data['state']
        self.action = data['action']
        self.next_state = data['next_state']
        self.reward = data['reward']
        self.not_done = data['not_done']
        self.size = len(self.state)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        
        return (
            self.state[ind],
            self.action[ind],
            self.next_state[ind],
            self.reward[ind],
            self.not_done[ind]
        )

def evaluate(agent, env_name, episodes=10):
    env = gym.make(env_name.value)
    scores = []
    
    for _ in range(episodes):
        state, _ = env.reset()
        done = False
        score = 0
        while not done:
            action = agent.select_action(state, threshold=0.3)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            score += 1
        scores.append(score)
        
    return np.mean(scores)

def test_bcq(model_path="models/bcq_actor_classical.h5"):
    """
    Loads the trained model and runs one episode with rendering.
    """
    env_name = Envs.CARTPOLE
    print(f"Initializing environment {env_name.value} with render mode 'human'...")
    
    # Initialize env with render_mode='human' for visualization
    try:
        env = gym.make(env_name.value, render_mode="human")
    except Exception as e:
        print(f"Warning: Could not initialize with render_mode='human' ({e}). Running without rendering.")
        env = gym.make(env_name.value)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Initialize Agent
    # Note: hidden_size and n_layers must match the training configuration
    agent = BCQClassical(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_size=256,
        n_layers=2
    )
    
    # Load weights
    if os.path.exists(model_path):
        print(f"Loading weights from {model_path}...")
        try:
            agent.actor.load_weights(model_path)
            print("Weights loaded successfully.")
        except Exception as e:
            print(f"Error loading weights: {e}")
            return
    else:
        print(f"Model file '{model_path}' not found. Please train the model first.")
        return

    print("Starting test episode...")
    state, _ = env.reset()
    done = False
    score = 0
    
    while not done:
        # Render is handled automatically by gym when render_mode='human'
        action = agent.select_action(state, threshold=0.3)
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        score += 1
        
    print(f"Test episode finished. Score: {score}")
    env.close()

def train_bcq(dataset_path, epochs=50, iterations_per_epoch=1000, batch_size=100):
    print(f"Loading dataset: {dataset_path}")
    replay_buffer = ReplayBufferBCQ(dataset_path)
    
    env_name = Envs.CARTPOLE
    dummy_env = gym.make(env_name.value)
    state_dim = dummy_env.observation_space.shape[0]
    action_dim = dummy_env.action_space.n
    
    # Initialize Agent
    agent = BCQClassical(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_size=128,
        n_layers=2
    )
    
    print("Starting training...")
    
    for epoch in range(epochs):
        loss = agent.train(replay_buffer, iterations=iterations_per_epoch, batch_size=batch_size)
        
        eval_score = evaluate(agent, env_name)
        
        print(f"Epoch {epoch+1}/{epochs} | "
              f"Critic Loss: {loss[0]:.4f} | "
              f"Actor Loss: {loss[1]:.4f} | "
              f"Eval Score: {eval_score:.2f}")
              
        if eval_score >= 500.0:
            print("Solved environment (Offline)!")
            agent.actor.save_weights("bcq_actor_classical.h5")
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, help="Path to .pkl dataset file (Required for training)")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--test", action="store_true", help="Load trained model and run one test episode with rendering")
    
    args = parser.parse_args()
    
    if args.test:
        test_bcq()
    else:
        if not args.dataset:
            parser.error("the following arguments are required: --dataset (unless using --test)")
        train_bcq(args.dataset, epochs=args.epochs)