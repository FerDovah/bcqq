from enum import Enum

BASE_PATH = 'data/'


class Envs(Enum):
    CARTPOLE = 'CartPole-v1'

class EncType(Enum):
    HIDDEN_SHIFT = 'hidden_shift'
    CONT_X = 'cont_x'
