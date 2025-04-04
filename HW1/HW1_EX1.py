# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(123) # Reproducibility, change for a different random realization

# Definition of the Gaussian distributions in a vector 
distributions = [
    {"index": 1, "prob": 0.15, "mean": -2, "var": 2},  # Gaussian 1
    {"index": 2, "prob": 0.25, "mean": 4, "var": 1},   # Gaussian 2
    {"index": 3, "prob": 0.35, "mean": 10, "var": 3},  # Gaussian 3
    {"index": 4, "prob": 0.25, "mean": 15, "var": 2}   # Gaussian 4
]

n = int(1e6)


#  Definition of indices and probabilities vectors of the 
indices = []
for dist in distributions:
    indices.append(dist["index"])

probs = []
for dist in distributions:
    probs.append(dist["prob"])


# Extraction of the n samples
samples = np.zeros(n) # Initialization as a vector of dimension n full of zeros

for i in range(n):
    chosen_distribution = np.random.choice(indices, p=probs)
    dist_params = distributions[chosen_distribution-1]  # Adjust index (Python work with 0-based indices)
    mean = dist_params["mean"]
    std_dev = np.sqrt(dist_params["var"])
    samples[i] = np.random.normal(mean, std_dev) # Numpy function for extracting one sample from a Gaussian ditribution with parameters in arguments    


# Compute the samples mean and variance
samples_mean = np.mean(samples)
samples_var = np.var(samples)


# Compute the theoretical mean with the conditional mean formula 
# E[X] = E[E[X|Y]]
theoretical_mean = np.sum([dist["mean"] * dist["prob"] for dist in distributions])


# Compute the theoretical variance with the conditional variance formula
# Var[X] = E[Var[X|Y]] + Var[E[X|Y]]
var_term1 = np.sum([dist["var"] * dist["prob"] for dist in distributions]) # E[Var[X|Y]]
var_term2 = np.sum([(dist["mean"] - theoretical_mean)**2 * dist["prob"] for dist in distributions]) # Var[E[X|Y]]
theoretical_var = var_term1 + var_term2


# Print the results for comparison
print(f"\n")
print(f"Theoretical mean: {theoretical_mean:.6f}, Samples mean: {samples_mean:.6f} \n")
print(f"Theoretical variance: {theoretical_var:.6f}, Samples variance: {samples_var:.6f} \n")