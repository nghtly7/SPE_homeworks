# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(377) # Reproducibility, change for a different experiment

# Definition of the Gaussian distributions 
distributions = [
    {"index": 1, "prob": 0.15, "mean": -2, "var": 2},  # Gaussian 1
    {"index": 2, "prob": 0.25, "mean": 4, "var": 1},   # Gaussian 2
    {"index": 3, "prob": 0.35, "mean": 10, "var": 3},  # Gaussian 3
    {"index": 4, "prob": 0.25, "mean": 15, "var": 2}   # Gaussian 4
]

n = int(1e6)

# Initializations
samples = np.zeros(n)
labels = np.zeros(n, dtype=int)

#  Definition of indices and probabilities vectors of the 
indices = []
for dist in distributions:
    indices.append(dist["index"])

probs = []
for dist in distributions:
    probs.append(dist["prob"])


# Extraction of the samples
for i in range(n):
    chosen_distribution = np.random.choice(indices, p=probs)
    labels[i] = chosen_distribution # Keep track of which distribution each sample came from
    
    # Find the distribution parameters by matching the chosen index
    dist_params = distributions[chosen_distribution-1]  # Adjust index (Python work with 0-based indices)
    mean = dist_params["mean"]
    std_dev = np.sqrt(dist_params["var"])
    
    samples[i] = np.random.normal(mean, std_dev)


# Compute the samples mean and variance
samples_mean = np.mean(samples)
print(f"Samples mean: {samples_mean:.6f}")

samples_var = np.var(samples)
print(f"Samples variance: {samples_var:.6f}")


# Compute the theoretical mean with the conditional mean formula 
# E[X] = E[E[X|Y]]
theoretical_mean = np.sum([dist["mean"] * dist["prob"] for dist in distributions])
print(f"Theoretical mean: {theoretical_mean:.6f}")

# Compute the theoretical variance with the conditional variance formula
# Var[X] = E[Var[X|Y]] + Var[E[X|Y]]
var_term1 = np.sum([dist["var"] * dist["prob"] for dist in distributions]) # E[Var[X|Y]]
var_term2 = np.sum([(dist["mean"] - theoretical_mean)**2 * dist["prob"] for dist in distributions]) # Var[E[X|Y]]
theoretical_var = var_term1 + var_term2
print(f"Theoretical variance: {theoretical_var:.6f}")
