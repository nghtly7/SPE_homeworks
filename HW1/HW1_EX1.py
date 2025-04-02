import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)

# Define the parameters for the four Gaussian distributions (without probability)
distributions = [
    {"mean": -2, "variance": 2},
    {"mean": 4, "variance": 1},
    {"mean": 10, "variance": 3},
    {"mean": 15, "variance": 2}
]

# Define the probabilities for each distribution
probabilities = [0.15, 0.25, 0.35, 0.25]

# Number of samples to generate
n_samples = 1e6

# Generate the dataset
# Choose which distribution each sample comes from using a random variable
distribution_indices = np.random.choice(
    len(distributions), 
    size=int(n_samples), 
    p=probabilities
)

# Generate samples from the chosen distributions
samples = np.zeros(int(n_samples))
labels = np.zeros(int(n_samples), dtype=int)

for i in range(len(distributions)):
    mask = (distribution_indices == i)
    n_dist_samples = np.sum(mask)
    
    if n_dist_samples > 0:
        mean = distributions[i]["mean"]
        std_dev = np.sqrt(distributions[i]["variance"])
        samples[mask] = np.random.normal(mean, std_dev, n_dist_samples)
        labels[mask] = i

# Calculate the overall mean and variance
overall_mean = np.mean(samples)
overall_variance = np.var(samples)

print(f"Overall mean: {overall_mean:.6f}")
print(f"Overall variance: {overall_variance:.6f}")

# Calculate the theoretical overall mean and variance using the law of total expectation and variance
theoretical_mean = sum(dist["mean"] * prob for dist, prob in zip(distributions, probabilities))
theoretical_variance = sum((dist["variance"] + dist["mean"]**2) * prob for dist, prob in zip(distributions, probabilities)) - theoretical_mean**2

print(f"Theoretical mean: {theoretical_mean:.6f}")
print(f"Theoretical variance: {theoretical_variance:.6f}")

# Verify conditional means and variances
print("\nConditional Statistics:")
print("Distribution | Count | Proportion | Mean (Empirical) | Mean (Theoretical) | Variance (Empirical) | Variance (Theoretical)")
print("-" * 110)

for i, dist in enumerate(distributions):
    mask = (labels == i)
    count = np.sum(mask)
    proportion = count / int(n_samples)
    
    if count > 0:
        conditional_mean = np.mean(samples[mask])
        conditional_variance = np.var(samples[mask])
        
        print(f"{i+1:12d} | {count:5d} | {proportion:.6f} | {conditional_mean:.6f} | {dist['mean']:.6f} | {conditional_variance:.6f} | {dist['variance']:.6f}")

# Plot the histogram of the samples
plt.figure(figsize=(12, 6))
plt.hist(samples, bins=100, density=True, alpha=0.7)

# Plot the theoretical mixture distribution
x = np.linspace(min(samples), max(samples), 1000)
mixture_pdf = np.zeros_like(x)

for dist, prob in zip(distributions, probabilities):
    mean = dist["mean"]
    std_dev = np.sqrt(dist["variance"])
    
    component_pdf = (1 / (np.sqrt(2 * np.pi * var))) * np.exp(-0.5 * ((x - mean) / std_dev) ** 2)
    mixture_pdf += prob * component_pdf

plt.plot(x, mixture_pdf, 'r-', linewidth=2, label='Theoretical PDF')
plt.title('Histogram of Samples vs Theoretical PDF')
plt.xlabel('Value')
plt.ylabel('Density')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('mixture_distribution.png')
plt.show()

# Verify the law of total expectation
# E[X] = E[E[X|Y]]
conditional_expectation_mean = sum(np.mean(samples[labels == i]) * np.sum(labels == i) / int(n_samples) for i in range(len(distributions)))
print(f"\nLaw of Total Expectation:")
print(f"E[X] = {overall_mean:.6f}")
print(f"E[E[X|Y]] = {conditional_expectation_mean:.6f}")

# Verify the law of total variance
# Var[X] = E[Var[X|Y]] + Var[E[X|Y]]
expected_conditional_variance = sum(np.var(samples[labels == i]) * np.sum(labels == i) / int(n_samples) for i in range(len(distributions)))
variance_conditional_expectation = sum((np.mean(samples[labels == i]) - overall_mean)**2 * np.sum(labels == i) / int(n_samples) for i in range(len(distributions)))

print(f"\nLaw of Total Variance:")
print(f"Var[X] = {overall_variance:.6f}")
print(f"E[Var[X|Y]] + Var[E[X|Y]] = {expected_conditional_variance:.6f} + {variance_conditional_expectation:.6f} = {expected_conditional_variance + variance_conditional_expectation:.6f}")