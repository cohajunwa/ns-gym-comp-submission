"""
Risk Averse Tree Search (RATS) algorithm
"""

import numpy as np
import gymnasium as gym
from itertools import combinations
from scipy.optimize import linprog
from math import isclose


class DecisionNode:
    """
    Decision node class, labelled by a state.
    """
    def __init__(self, parent, state, weight, is_terminal):
        """
        Args:
            parent (ChanceNode): The parent node of the decision node.
            state (Union[int,np.ndarray]): Environment state.
            weight (float): Probability to occur given the parent (state-action pair)
            is_terminal (bool): Is the state terminal.
            reward (float): immediate reward for reaching this state.
        """
        self.parent = parent
        self.state = state
        self.weight = weight  # Probability to occur given the parent (state-action pair)
        self.is_terminal = is_terminal
        if self.parent is None:  # Root node
            self.depth = 0
        else:  # Non root node
            self.depth = parent.depth + 1
        self.children = []
        self.value = 0.0


class ChanceNode:
    """
    Chance node class, labelled by a state-action pair.
    The state is accessed via the parent attribute.
    """
    def __init__(self, parent, action):
        """
        Args:
            parent (DecicionsNode): Parent node of the chance node, a decision node.
            action (int): Action taken from the parent node, ie state_1 has child (state_2,action_1) say 
        """
        self.parent = parent
        self.action = action
        self.depth = parent.depth
        self.children = []
        self.value = 0.0


class RATS:
    """
    RATS agent
    """
    def __init__(self, env: gym.Env, initial_state, gamma = 0.9, max_depth = 4, L_r = 0, L_p = 1.0, alpha = 0.5):
        self.env = env # current environment of NS-MDP

        self.action_space = env.action_space
        self.num_actions = self.action_space.n
        self.ncol = env.unwrapped.ncol # number of columns in grid

        self.gamma = gamma # discount factor
        self.max_depth = max_depth

        self.initial_state = initial_state # initial state to perform RATS from, agent's current position
        self.L_r = L_r
        self.L_p = L_p
        self.alpha = alpha 

        self.V = self.value_iteration(self.env)
        

    def value_iteration(self, env, threshold=1e-4):
        """
        Implements Value Iteration
        :param threshold: threshold for convergence
        :return: (near) Optimal Value
        """
        V = np.zeros(env.nS)
        while True:
            delta = 0
            for state in range(len(V)):
                v = V[state]
                
                V[state] = max(
                    sum(
                        prob * (reward + self.gamma * V[next_state]) for (prob, next_state, reward, _) in env.P[state][action]
                        ) # utility for taking action
                    for action in range(self.num_actions)
                ) # maximize over the utilities gained for each action
                
                delta = max(delta, abs(v - V[state]))

            if delta < threshold:
                break
        return V
    
    
    def distances_matrix(self, states):
        """
        Return the distance matrix D corresponding to the states of the input array.
        D[i,j] = distance(si, sj)
        """
        def distance(s1, s2):
            """
            Return the Manhattan distance between the positions of states s1 and s2 on the FrozenLake grid
            """
            row1, col1 = s1 // self.ncol, s1 % self.ncol 
            row2, col2 = s2 // self.ncol, s2 % self.ncol

            return abs(row1 - row2) + abs(col1 - col2)
    
        n = len(states)
        D = np.zeros(shape=(n, n))
        for i in range(n):
            for j in range(i+1, n):
                D[i,j] = distance(states[i], states[j])
                D[j,i] = distance(states[i], states[j])
        return D


    def build_tree(self, node: DecisionNode | ChanceNode, env: gym.Env):
        """
        Recursively build an empty tree.
        :param node: () current node
        :param env: () environment
        :return: None
        """
        if type(node) is DecisionNode:  # DecisionNode
            if node.depth < self.max_depth:
                for a in range(self.num_actions):
                    node.children.append(ChanceNode(node, a))
            else:  # Reached maximum depth
                return None
            
        else:  # ChanceNode
            state, action = node.parent.state, node.action # type: ignore

            for prob, next_state, _, is_terminal in env.P[state][action]:
                node.children.append(
                    DecisionNode(
                        parent = node,
                        state = next_state,
                        weight = prob,
                        is_terminal = is_terminal
                    )
                )

        for ch in node.children:
            if type(ch) is DecisionNode:
                if not ch.is_terminal:
                    self.build_tree(ch, env)
            else:  # ChanceNode
                self.build_tree(ch, env)

    def initialize_tree(self, env: gym.Env):
        """
        Initialize an empty tree.

        The tree is composed with all the possible actions as chance nodes and all the
        possible state as decision nodes.

        The used model is the snapshot MDP provided by the environment at the time of
        the environment.

        The depth of the tree is defined by the self.max_depth attribute of the agent.

        The used heuristic for the evaluation of the leaf nodes that are not terminal
        nodes is defined by the function self.heuristic_value.

        :param env: () environment
        :param done: (bool)
        :return: (DecisionNode) root node of the created tree
        """
        root = DecisionNode(parent = None, state = self.initial_state, weight = 1, is_terminal = False)
        self.build_tree(root, env)
        return root

    def minimax(self, node: DecisionNode | ChanceNode, env):
        """
        Recursive minimax calls.
        :param node: () current node
        :param env: () environment
        :return: value of the current node
        """
        
        if type(node) is DecisionNode:
            if node.depth == self.max_depth or node.is_terminal:
                # assert node.value is None, 'Error: node value={}'.format(node.value) # ensure node value hasn't been set yet

                node.value = self.heuristic_value(node, env)
            else:
                v = float('-inf')
                for ch in node.children:
                    v = max(v, self.minimax(ch, env))  # max operator

                # assert node.value is None, 'Error: node value={}'.format(node.value) # ensure node value hasn't been set yet
                node.value = v # Set value at node to be max of values of all children
                
        else:  # ChanceNode
            self.set_worst_case_distribution(node, env)  # min operator, sets the weights and values of the children

            v = self.gamma * sum(ch.weight * ch.value for ch in node.children)

            state = node.parent.state
            action = node.action

            R = sum(prob * reward for prob, _, reward, _ in env.P[state][action]) # expected reward
            v += R - self.L_r  * node.depth

            # assert node.value is None, 'Error: node value={}'.format(node.value)
            node.value = v

        return node.value

    def set_worst_case_distribution(self, node, env):
        """
        Modify the weights of the children so that the worst case distribution is set wrt their values.
        :param node: ()
        :param env: () environment
        :return: None
        """
        assert type(node) is ChanceNode, 'Error: node type={}'.format(type(node))
        # Set values recursively
        for ch in node.children:
            self.minimax(ch, env)

        c = node.depth * self.L_p # L_p |t - t0| in paper

        v = np.asarray(list(ch.value for ch in node.children)) # list of values of all child nodes
        w0 = np.asarray(list(ch.weight for ch in node.children)) # list of weights of all child nodes

        d = self.distances_matrix(np.asarray(list(ch.state for ch in node.children)))
        
        w = self.worstcase_distribution_direct_method(v, w0, c, d)

        for i in range(len(w)):
            node.children[i].weight = w[i]
    

    def worstcase_distribution_direct_method(self, v, w0, c, d):
        def close(a, b, r=13):
            return isclose(round(a, r), round(b, r), rel_tol=1e-12, abs_tol=0.0)
        
        def closevec(u, v, r=13):
            assert len(u) == len(v), 'Error: vectors have different lengths: len(u)={} len(v)={}'.format(len(u), len(v))
            for i in range(len(u)):
                if not close(u[i], v[i], r):
                    return False
            return True
        
        def wass_dual(u, v, d):
            """
            Compute the 1-Wasserstein distance between u (shape=n) and v (shape=n) given the distances matrix d (shape=(n,n)).
            Use the dual formulation.
            """

            k = np.argmax(v)
            return np.sum(u * d[:, k]) # works because v = [0, ..0, 1, 0, ...0]
        
        def clean_distribution(w):
            for i in range(len(w)):
                if close(w[i], 0.0):
                    w[i] = 0.0
                else:
                    assert w[i] > 0.0, 'Error: negative weight computed ({}th index): w={}'.format(i, w)
            return w

        n = len(v)
        if close(c, 0.0) or closevec(v, v[0] * np.ones(n)):
            return w0

        # worst case distribution -> assign 1 to index corresponding to state with lowest value, 0 elsewhere
        w_worst = np.zeros(n)
        w_worst[np.argmin(v)] = 1.0

        wasserstein_dist = wass_dual(w_worst, w0, d)
        if (wasserstein_dist <= c):
            return w_worst
        
        lbd = c / wasserstein_dist # lambda

        w = (1.0 - lbd) * w0 + lbd * w_worst
        return clean_distribution(w)


    def heuristic_value(self, node, env): 
        """
        Return the heuristic value of the input node:
        value of state - alpha * num holes surrounding state * (1 - p_intended)
        :param node: ()
        :param env: () environment
        :return: value of state represented by node
        """

        state = node.state        
        p_intended = env.transition_prob[0] # prob of moving towards intended direction

        nrow, ncol = env.unwrapped.nrow, env.unwrapped.ncol
        desc = env.unwrapped.desc
        row, col = state // ncol, state % ncol
        num_holes = 0
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            r, c = row + dr, col + dc
            if 0 <= r < nrow and 0 <= c < ncol:
                if desc[r][c] == b'H':
                    num_holes += 1
       
        return self.V[node.state] -  self.alpha * num_holes * (1 - p_intended)

    def act(self):
        """
        Compute the entire RATS procedure
        :param done: (bool) terminal state or not
        :return: computed action
        """        
        root = self.initialize_tree(self.env)
        self.minimax(root, self.env)
        return max(root.children, key=lambda ch: ch.value).action
