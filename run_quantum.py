import argparse
import tensorflow as tf
from src.utils.limit_thread_usage import set_thread_usage_limit
set_thread_usage_limit(10, tf)

from config import BASE_PATH, Envs
from experiment_runner import parallelize_cp_q


hyperparams = [{
    'episodes': [1000],
    'batch_size': [16],
    'epsilon': [1],
    'epsilon_decay': [0.99],
    'epsilon_min': [0.01],
    'gamma': [0.99],
    'update_after': [1],
    'update_target_after': [1],
    'learning_rate': [0.001],
    'learning_rate_in': [0.001],
    'learning_rate_out': [0.1],
    'circuit_depth': [5],
    'epsilon_schedule': ['fast'],
    'use_reuploading': True,
    'trainable_scaling': True,
    'trainable_output': True,
    'output_factor': 1,
    'reps': 10,
    'env': Envs.CARTPOLE,
    'save': True,
    'test': False
},
{
    'episodes': [1000],
    'batch_size': [64],
    'epsilon': [1],
    'epsilon_decay': [0.99],
    'epsilon_min': [0.01],
    'gamma': [0.99],
    'update_after': [10],
    'update_target_after': [30],
    'learning_rate': [0.001],
    'learning_rate_in': [0.001],
    'learning_rate_out': [0.1],
    'circuit_depth': [10],
    'epsilon_schedule': ['fast'],
    'use_reuploading': True,
    'trainable_scaling': True,
    'trainable_output': True,
    'output_factor': 1,
    'reps': 8,
    'env': Envs.CARTPOLE,
    'save': True,
    'test': False
},
{
    'episodes': [1000],
    'batch_size': [32],
    'epsilon': [1],
    'epsilon_decay': [0.99],
    'epsilon_min': [0.01],
    'gamma': [0.99],
    'update_after': [10],
    'update_target_after': [30],
    'learning_rate': [0.001],
    'learning_rate_in': [0.001],
    'learning_rate_out': [0.1],
    'circuit_depth': [15],
    'epsilon_schedule': ['fast'],
    'use_reuploading': True,
    'trainable_scaling': True,
    'trainable_output': True,
    'output_factor': 1,
    'reps': 10,
    'env': Envs.CARTPOLE,
    'save': True,
    'test': False
},
{
    'episodes': [1000],
    'batch_size': [16],
    'epsilon': [1],
    'epsilon_decay': [0.99],
    'epsilon_min': [0.01],
    'gamma': [0.99],
    'update_after': [10],
    'update_target_after': [30],
    'learning_rate': [0.001],
    'learning_rate_in': [0.001],
    'learning_rate_out': [0.1],
    'circuit_depth': [20],
    'epsilon_schedule': ['fast'],
    'use_reuploading': True,
    'trainable_scaling': True,
    'trainable_output': True,
    'output_factor': 1,
    'reps': 10,
    'env': Envs.CARTPOLE,
    'save': True,
    'test': False
},
{
    'episodes': [1000],
    'batch_size': [64],
    'epsilon': [1],
    'epsilon_decay': [0.99],
    'epsilon_min': [0.01],
    'gamma': [0.99],
    'update_after': [10],
    'update_target_after': [30],
    'learning_rate': [0.001],
    'learning_rate_in': [0.001],
    'learning_rate_out': [0.1],
    'circuit_depth': [25],
    'epsilon_schedule': ['fast'],
    'use_reuploading': True,
    'trainable_scaling': True,
    'trainable_output': True,
    'output_factor': 1,
    'reps': 10,
    'env': Envs.CARTPOLE,
    'save': True,
    'test': False
},
{
    'episodes': [1000],
    'batch_size': [16],
    'epsilon': [1],
    'epsilon_decay': [0.99],
    'epsilon_min': [0.01],
    'gamma': [0.99],
    'update_after': [10],
    'update_target_after': [30],
    'learning_rate': [0.001],
    'learning_rate_in': [0.001],
    'learning_rate_out': [0.1],
    'circuit_depth': [30],
    'epsilon_schedule': ['fast'],
    'use_reuploading': True,
    'trainable_scaling': True,
    'trainable_output': True,
    'output_factor': 1,
    'reps': 10,
    'env': Envs.CARTPOLE,
    'save': True,
    'test': False
}]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--hyper", type=int, default=1, help="Index of hyperparameters to use (1-based)")
    parser.add_argument("--test", action="store_true", help="Run in test mode")
    
    args = parser.parse_args()
    
    idx = args.hyper - 1
    if idx < 0 or idx >= len(hyperparams):
        print(f"Error: Hyperparameter index {args.hyper} out of range (1-{len(hyperparams)})")
        exit(1)
        
    params = hyperparams[idx]
    
    if args.test:
        params['test'] = True
        params['save'] = False

    params['save_as'] = f"quantum_hyper_{args.hyper}"
        
    # Use a temporary path for now as requested
    path = ".data/tmp/quantum/" + params['env'].value + "/"
    
    print(f"Running experiment {args.hyper} with params: {params}")
    parallelize_cp_q(params, path)
