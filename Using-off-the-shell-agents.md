Several off-the-shell continuous action space agents are provided at the moment I wrote this tutorial, including DDPG, SAC, TD3, D4PG, DrQ. Popular techniques like Prioritized and Hindsight Experience Replay are also available. These implementations were created to match the ones described in their academic papers. 

I have made them all compatible with environments with open AI gym-like APIs. However, if you are using non-gym-style environments, you will need to convert your environment into a gym.Env object first.

### Common usage
Except for D4PG, other agent classes expect at least two arguments. Take DDPG as an example:
```
class DDPG(Agent):
    def __init__(self, algo_params, env, transition_tuple=None, path=None, seed=-1):
        ...
```
- `algo_params` should be a Python dictionary that contains algorithmic parameters, such as learning rates.
- `env` should be an Open AI Gym-like environment **instance**, such as one made like this `env = pybullet_envs.make("Walker2DBulletEnv-v0")`
- `transition_tuple` should be a Python `namedtuple`. This is used for storing, managing and sampling collected experiences. More details are covered in the [utility section](https://github.com/IanYangChina/DRL_Implementation/wiki/Utility-classes).
- `path` a string that specifies the base directory for saving checkpoints, learning curves, etc.
- `seed` a random seed number.

As for the parameter dictionary, it differs. In the [example folder](https://github.com/IanYangChina/DRL_Implementation/tree/master/drl_implementation/examples) or the [drl_imp_test repo](https://github.com/IanYangChina/drl_imp_test), you can find out what parameters to set before creating an agent. Please refer to their academic papers for understanding these parameters, though many of them are self-explaining. You can write them in your run script (like I did), or store them in a .xml file and load it into a dictionary object using the yaml module. Here is an example:
```
import os
import pybullet_envs
from drl_implementation import DDPG

ddpg_params = {
    'prioritised': True,            # whether to use prioritised experience replay
    'memory_capacity': int(1e6),
    'actor_learning_rate': 0.001,
    'critic_learning_rate': 0.001,
    'Q_weight_decay': 0.0,
    'update_interval': 1,           # the number of env steps between two consecutive learning call
    'batch_size': 100,
    'optimization_steps': 1,        # the number of optimizer steps (batches) per learning call
    'tau': 0.005,                   # for polyak averaging target network update
    'discount_factor': 0.99,
    'discard_time_limit': True,     # whether to treat the final step of an episode as an MDP termination
    'warmup_step': 2500,            # the number of random actions used to collect experiences at the beginning
    'observation_normalization': False,

    'training_episodes': 101,
    'testing_gap': 10,
    'testing_episodes': 10,
    'saving_gap': 50,
}
path = os.path.dirname(os.path.realpath(__file__))
env = pybullet_envs.make("Walker2DBulletEnv-v0")
agent = DDPG(algo_params=ddpg_params, env=env, path=path, seed=12345)
agent.run()
```