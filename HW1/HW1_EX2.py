# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(53) # Reproducibility, change for a different random realization

# Number of samples for generating the two distributions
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

print(f"Estimated Probability: {probability:.5f}")
print(f"Estimated Probability in percentage: {probability*100:.5f}%")

# Print the maximum value generated in the exponential distribution
max_exponential_value = np.max(exponential_samples)
print(f"Maximum value generated in the exponential distribution: {max_exponential_value:.5f}")

# Plotting of the exponential and uniform histograms
figsize=(10,5)

plt.figure(figsize=figsize)
plt.hist(exponential_samples, bins=1000, alpha=0.6, color='blue', label='Exponential (mean=1)', density=True)
plt.hist(uniform_samples, bins=1000, alpha=0.6, color='orange', label='Uniform [0,5]', density=True)
plt.xlabel("Sample Value")
plt.ylabel("PDF")
plt.title("Histograms of Exponential and Uniform distributions")
plt.legend()
plt.grid(True)
plt.show()

# Scatter plotting of a 1000 consecutive generated samples choosen randomly
scatter_samples = 1000      # Number of samples plotted
random_index = np.random.randint(0, n - scatter_samples + 1)    # Random number in [0,1000000]
exp_samples_subset = exponential_samples[random_index:random_index + scatter_samples]   # Create subsets starting from random_index to random_index + 1000
uni_samples_subset = uniform_samples[random_index:random_index + scatter_samples]
x_range = np.arange(random_index, random_index + scatter_samples)   # For plotting on the x-axis the actual indexes of the chosen samples

plt.figure(figsize=figsize)
plt.scatter(x_range, exp_samples_subset, color='blue', alpha=0.5, label='Exponential Samples')
plt.scatter(x_range, uni_samples_subset, color='orange', alpha=0.5, label='Uniform Samples')
plt.xlabel("Sample Index")
plt.ylabel("Value")
plt.title("Scatter Plot of Generated Samples")
plt.legend()
plt.grid(True)
plt.show()