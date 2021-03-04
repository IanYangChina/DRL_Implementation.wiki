There are many commonly seen DRL components integrated in this packages, such as exploration strategies, replay buffers, etc. You can use them for your own agent class.

#### 1. Exploration strategy

The most common exploration strategy for discrete action agent is the e-greedy with either exponential or linear decay. It has been used vastly in the literature. In my implementation, the `__call__` function returns a `bool` variable according to the decay equation, indicating whether the agent should explore or exploit. An example of using e-greedy exploration can be found in the [DQN agent](https://github.com/IanYangChina/DRL_Implementation/blob/f07783593b26699e7048239cfc506a99bd6c61a6/drl_implementation/agent/discrete_action/dqn.py#L165). Here's a minimal example:
```
from drl_implementation.agent.utils.exploration_strategy import LinearDecayGreedy

current_timestep = 2000
explore = LinearDecayGreedy(count=current_timestep)
if explore():
    # do random action
else:
    # do greedy action
```

Then there are three most common used strategies for continuous action agents:
- [OU noise](https://en.wikipedia.org/wiki/Ornstein%E2%80%93Uhlenbeck_process), first publicly known from the DDPG paper.
- Gaussian noise (with and without e-greedy), used in the TD3, D4PG and HER paper. I use it for the DDPG agent as well.
- [Auto-adjusting e-greedy Gaussion](https://doi.org/10.1109/TNNLS.2021.3059912), used in my previous paper of hierarchical multi-goal RL. It uses separate Gaussian distribution and e-greedy probability for different sub-goals, decaying them w.r.t. their testing success rates.

In my implementation, the `__call__` function returns either a random action or a noisy action, it expects a greedy action as input. Examples can be found in the above mentioned agent scripts, say [TD3](https://github.com/IanYangChina/DRL_Implementation/blob/f07783593b26699e7048239cfc506a99bd6c61a6/drl_implementation/agent/continuous_action/td3.py#L124). Here's a minimal example:
```
from drl_implementation.agent.utils.exploration_strategy import GaussianNoise

# A Gaussian distribution with 0 mean and 0.2 deviation
explore = GaussianNoise(action_dim=(3,), action_max=1.0, mu=0, sigma=0.2)
action = np.array([0.5, 0.5, 0.5])  # compute this with a neural net
action = explore(action)
```

#### 2. Replay buffers
I currently use namedtuple-based replay buffers, which use a predefined Python namedtuple to store the collected experiences. For example:
- `t = namedtuple("transition", ('state', 'action', 'next_state', 'reward', 'done'))`

Together with the built-in `zip()` method, the sampling codes can be quite easy to understand and access. I have implemented buffers for standard RL and goal-conditioned RL, with prioritised and hindsight experience replay. To facilitate HER, the goal-conditioned buffer was designed to store complete trajectories separately and push them into the sampling list before the next learning call. Goal relabelling often happens before the push. All goal sampling strategies were implemented.

There is a `make_buffer(...)` function available for you to create a buffer. However, it is commonly unnecessary to create your own buffer, as the `__init__` method of the base agent class does it for you. You may pass your own transition namedtuple to the base agent, but be careful with the goal-relabelling methods, which depends on the naming of the namedtuple. Here's a minimal example with a custom transition tuple:
```
from collections import namedtuple
from drl_implementation.agent.utils.replay_buffer import make_buffer

transition = namedtuple("transition", ('state', 'action', 'value', 'next_state', 'reward', 'done', 'multistep_return'))

buffer = make_buffer(mem_capacity=1e6, transition_tuple=transition, prioritised=True, seed=12345)
```
The buffer instance is normally called in the interaction codes and the learning codes of a specific agent. The call to store data was integrated into the base agent class (the `_remember(...)` function). So normally, you only need to call `buffer.sample(batch_size=256)` method before updating your neural networks, and `_remember(...)` after every env timestep. Open up an agent script, and look for these two calls in the `_interact(...)` and `_learn(...)` methods.

#### 3. Networks
The network modules provide policy and critic networks with standard architectures. All MLP networks use a three-layer architecture with 256 hidden units and relu activations. All convolutional encoder networks use a four-conv-layer architecture. Both deterministic and stochastic actor networks are available. They are normally imported in each specific agent class, as different agents use different networks. MLP and Conv networks are stored in separate scripts:
- `utils.networks_mlp`, see [DDPG](https://github.com/IanYangChina/DRL_Implementation/blob/master/drl_implementation/agent/continuous_action/ddpg.py), [SAC](https://github.com/IanYangChina/DRL_Implementation/blob/master/drl_implementation/agent/continuous_action/sac.py) for how to use MLP networks.
- `utils.networks_conv`, see [DQN](https://github.com/IanYangChina/DRL_Implementation/blob/master/drl_implementation/agent/discrete_action/dqn.py), [DrQ](https://github.com/IanYangChina/DRL_Implementation/blob/master/drl_implementation/agent/continuous_action/sac_DrQ.py) for how to use Conv networks. Note that image matrices are divided by 255. in the `forward(...)` function of each encoder, if `uint8` values detected.

#### 4. Normalizer
Another often used component is state-input normalization, which refers to the [Z-score normalization](https://en.wikipedia.org/wiki/Standard_score) in most DRL algorithms. The mean and deviation used to normalize an input are calculated using all the states encountered so far in a training procedure. 

As the replay buffer, the normalizer is setup in the base agent's `__init__` function, which requires the child-agent class to provide some information of the target environment. For example, the dimension of the state space. However, in the child-agent class, the normalizer needs to be called to normalize inputs, store historical states and update the statistics at some point of the training procedure. Open up a state-based agent, and try to look for the call to `self.normalizer...` in the `_interact(...)`, `_select_action(...)` and `_learn(...)` methods.

Note that, the `_save_statistics(...)` and `_load_network(...)` methods in the base agent class will save and load the historical statistics for computing normalization automatically, when not using image inputs.

#### 5. Other stuff

1. Custom gym environment wrappers can be useful when things like *action repeat*, *frame stack* are needed. It can also be used to convert a state-based environment into an image-based one. I have used two wrappers so far, one for frame stack and another for converting the pybullet-gym environment into image-based tasks. See the [DrQ](https://github.com/IanYangChina/DRL_Implementation/blob/master/drl_implementation/agent/continuous_action/sac_DrQ.py) agent's `__init__` method.
    - `from drl_implementation.agent.utils.env_wrapper import FrameStack, PixelPybulletGym`

2. Plotting, as always. I have been using some custiom matplotlib functions to visualize performances. You can find usages in the base agent's `_plot_statistics(...)` method. I may switch to other logger and tensorboard in the future, but currently I'm satisfied with them :)