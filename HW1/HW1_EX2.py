# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(54) # Reproducibility, change for a different random realization

n = int(1e6)

# Generate n samples from an exponential distribution with mean=1
mean=1
exponential_samples = np.random.exponential(scale=mean, size=n)

# Generate n samples from a uniform distribution in [0,5]
uniform_samples = np.random.uniform(0, 5, size=n)

# Compute the probability that exponential_samples[i] > uniform_samples[i] with i = 0,1,...,n
count = 0
for i in range(n):
    if exponential_samples[i] > uniform_samples[i]:
        count += 1
probability = count / n

# Print the results
print(f"\n")
print(f"Number of exponential samples greater than uniform: {count} \n")
print(f"Estimated Probability: {probability:.5f} \n")
print(f"Estimated Probability in percentage: {probability*100:.5f}% \n")
