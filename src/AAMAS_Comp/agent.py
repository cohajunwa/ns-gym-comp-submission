
from typing import Dict
import numpy as np
from AAMAS_Comp.base_agent import ModelBasedAgent, ModelFreeAgent
from AAMAS_Comp.rats import RATS

"""Implement your code here. 
"""

class MyModelBasedAgent(ModelBasedAgent):

    def __init__(self):
        """YOUR CODE HERE
        """
        self.rats = None
        self._action_space = None


    def get_action(self, obs: Dict, planning_env):
        """YOUR CODE HERE
        """
        state = obs['state']
        self.rats = RATS(planning_env, state, L_p = 0.9, alpha = 0.5)
        return self.rats.act()

    
    def set_seed(self, seed):
        np.random.seed(seed)
    

class MyModelFreeAgent(ModelFreeAgent):

    def __init__(self):
        """YOUR CODE HERE
        """
        raise NotImplementedError

    def get_action(self, obs):
        """YOUR CODE HERE
        """
        return None
    
    def set_seed(self, seed):
        raise NotImplementedError

    




