import random
import time
from copy import copy

from config import BASE_PATH, Envs
from src.quantum.training import QLearningCartpole, QLearningCartpoleClassical


def parallelize_cp_q(hyperparams, path=BASE_PATH):
    _run_cp_q([hyperparams, path])


def _run_cp_q(args):
    hyperparams, path = args

    save = hyperparams.get('save', True)
    save_as = hyperparams.get('save_as')
    test = hyperparams.get('test', False)

    if save_as is None:
        timestamp = time.localtime()
        save_as = time.strftime("%Y-%m-%d_%H-%M-%S", timestamp) + '_' + str(random.randint(0, 1000))

    hps = hyperparams.copy()
    
    # Flatten single-element lists if they exist (handling the legacy structure)
    for key, value in hps.items():
        if isinstance(value, list) and len(value) == 1:
            hps[key] = value[0]

    for i in range(hyperparams.get('reps', 1)):
        save_as_instance = copy(save_as)
        if hyperparams.get('reps', 1) > 1:
            save_as_instance += f'_{i}'

        cpq = QLearningCartpole(
            hyperparams=hps,
            env_name=hps.get('env', Envs.CARTPOLE),
            save=save,
            save_as=save_as_instance,
            path=path,
            test=test)

        cpq.perform_episodes()


def parallelize_cp_c(hyperparams, path=BASE_PATH):
    _run_cp_c([hyperparams, path])


def _run_cp_c(args):
    hyperparams, path = args

    save = hyperparams.get('save', True)
    save_as = hyperparams.get('save_as')
    test = hyperparams.get('test', False)

    if save_as is None:
        timestamp = time.localtime()
        save_as = time.strftime("%Y-%m-%d_%H-%M-%S", timestamp) + '_' + str(random.randint(0, 1000))

    hps = hyperparams.copy()
    
    # Flatten single-element lists if they exist
    for key, value in hps.items():
        if isinstance(value, list) and len(value) == 1:
            hps[key] = value[0]

    for i in range(hyperparams.get('reps', 1)):
        save_as_instance = copy(save_as)
        if hyperparams.get('reps', 1) > 1:
            save_as_instance += f'_{i}'

        cpc = QLearningCartpoleClassical(
            hyperparams=hps,
            env_name=hps.get('env', Envs.CARTPOLE),
            save=save,
            save_as=save_as_instance,
            path=path,
            test=test)

        cpc.perform_episodes()
