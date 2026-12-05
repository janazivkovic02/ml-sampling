"""
Source:  Li, Zrnic & Candès (2025), "Robust Sampling for Active Statistical
         Inference", NeurIPS. arXiv:2511.08991
Code:    https://github.com/lphLeo/Robust-Active-Statistical-Inference
File:    utils_optimization.py, class MinMaxOptimizer_l2 (lines 12-62)

Kopirano i adaptirano za potrebe ovog projekta, sa sledećim izmenama:
- uklonjen L1 regularizator (nije potreban za moj problem)

Kako se koristi: videti choose_r() u estimators.py, koji koristi MinMaxOptimizer_l2 da pronađe optimalno r za robust sampling.
"""
from typing import Tuple

import numpy as np


class MinMaxOptimizer_l2:
    def __init__(self, e_hat: np.ndarray, pi: np.ndarray, nb: float, n: int, constraint_sum: float):
        """
        Initialize the optimizer with known parameters
        
        Args:
            e_hat: Array of error terms
            pi: Array of pi values
            nb: nb parameter
            n: Number of samples
            constraint_sum: Sum constraint for delta
        """
        self.e_hat = e_hat
        self.pi = pi
        self.nb = nb
        self.n = n
        self.constraint_sum = constraint_sum
        self.n_nonzero = np.sum(self.pi != 0)
        self.nonzero_mask = self.pi != 0
        
    def objective_function(self, r: float) -> float:
        ratio = self.nb / self.n
        denominator = self.pi ** (1 - r) * ratio ** r / np.sum(self.pi ** (1 - r) * ratio ** r) * self.nb
        denominator = np.clip(denominator, 0, 1)
        terms = (self.e_hat[self.nonzero_mask]**2) / denominator[self.nonzero_mask]
        return (np.sum(terms)  + self.constraint_sum * np.sqrt(np.sum(1/denominator[self.nonzero_mask]**2))) / self.n_nonzero if self.n_nonzero > 0 else 0
    
    def  optimize(self, r_bounds: Tuple[float, float] = (0, 1),
             r_steps: int = 100) -> Tuple[float, float]:
        """
        Solve the optimization problem
        
        Args:
            r_bounds: Tuple of (min_r, max_r) to search
            r_steps: Number of steps for r grid search
            
        Returns:
            Tuple of (optimal_value, optimal_r)
        """
        r_values = np.linspace(r_bounds[0], r_bounds[1], r_steps)

        best_value = float('inf')
        best_r = None
        obj_values = []
        for r in r_values:
            value = self.objective_function(r)
            obj_values.append(value)
            if value < best_value:
                best_value = value
                best_r = r
                
        if best_r is None:
            raise RuntimeError("Optimization failed to find an optimal r")
                
        return float(best_value), best_r