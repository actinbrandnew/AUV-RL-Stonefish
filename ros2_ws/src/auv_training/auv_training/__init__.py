"""
AUV训练包
包含Gym环境封装和DDPG训练节点
"""

from .gym_env import make_env
from .ddpg_node import DDPGTrainingNode

__all__ = ['make_env', 'DDPGTrainingNode']
