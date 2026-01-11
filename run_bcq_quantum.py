import numpy as np
import tensorflow as tf
import gymnasium as gym
import pickle
import argparse
import os

# Import the Quantum BCQ Agent
from src.bcq.bcq_model_quantum import BCQQuantum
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

def evaluate(agent, env_name, episodes=5):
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

def test_bcq_quantum(model_prefix="bcq_quantum"):
    """
    Loads the trained quantum model and runs one episode with rendering.
    """
    env_name = Envs.CARTPOLE
    print(f"Initializing environment {env_name.value}...")
    
    try:
        env = gym.make(env_name.value, render_mode="human")
    except:
        env = gym.make(env_name.value)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Initialize Agent (Must match training config)
    agent = BCQQuantum(
        state_dim=state_dim,
        action_dim=action_dim,
        circuit_depth=5, # Ensure this matches training
        use_reuploading=True
    )
    
    # Load weights
    print(f"Loading weights from {model_prefix}...")
    try:
        agent.load_weights(model_prefix)
        print("Weights loaded.")
    except Exception as e:
        print(f"Error loading weights: {e}")
        return

    print("Starting test episode...")
    state, _ = env.reset()
    done = False
    score = 0
    
    while not done:
        action = agent.select_action(state, threshold=0.3)
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        score += 1
        
    print(f"Test episode finished. Score: {score}")
    env.close()

def train_bcq(dataset_path, epochs=20, iterations_per_epoch=100, batch_size=32):
    print(f"Loading dataset: {dataset_path}")
    replay_buffer = ReplayBufferBCQ(dataset_path)
    
    env_name = Envs.CARTPOLE
    dummy_env = gym.make(env_name.value)
    state_dim = dummy_env.observation_space.shape[0]
    action_dim = dummy_env.action_space.n
    
    # Initialize Quantum Agent
    # Adjust circuit_depth and use_reuploading based on your 'training.py' prefs
    agent = BCQQuantum(
        state_dim=state_dim,
        action_dim=action_dim,
        circuit_depth=5, 
        learning_rate=0.01,
        use_reuploading=True,
        trainable_scaling=True,
        output_factor=1.0
    )
    
    print("Starting training...")
    save_prefix = "models/bcq_quantum"
    if not os.path.exists("models"):
        os.makedirs("models")

    for epoch in range(epochs):
        loss = agent.train(replay_buffer, iterations=iterations_per_epoch, batch_size=batch_size)
        
        # Eval fewer episodes to save time on quantum simulation
        eval_score = evaluate(agent, env_name, episodes=3)
        
        print(f"Epoch {epoch+1}/{epochs} | "
              f"Critic Loss: {loss[0]:.4f} | "
              f"Actor Loss: {loss[1]:.4f} | "
              f"Eval Score: {eval_score:.2f}")
              
        if eval_score >= 490.0:
            print("Solved environment (Offline)!")
            agent.save_weights(save_prefix)
            break
            
        # Save periodically
        if (epoch + 1) % 5 == 0:
             agent.save_weights(save_prefix)

    agent.save_weights(save_prefix)
    print(f"Training finished. Models saved to {save_prefix}_*.h5")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, help="Path to .pkl dataset file")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--test", action="store_true", help="Run test episode")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (Keep small for Quantum)")
    
    args = parser.parse_args()
    
    if args.test:
        test_bcq_quantum("models/bcq_quantum")
    else:
        if not args.dataset:
            parser.error("the following arguments are required: --dataset")
        train_bcq(args.dataset, epochs=args.epochs, batch_size=args.batch_size)