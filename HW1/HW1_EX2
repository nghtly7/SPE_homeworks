# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt

def simulate_probability(n_samples=1000000):
    # Generate n_samples from an exponential distribution with mean 1 (λ = 1)
    exp_samples = np.random.exponential(scale=1, size=n_samples)

    # Generate n_samples from a uniform distribution in [0,5]
    uniform_samples = np.random.uniform(0, 5, size=n_samples)

    # Compute the probability that exp_sample > uniform_sample
    probability = np.mean(exp_samples > uniform_samples)

    return probability, exp_samples, uniform_samples

if __name__ == "__main__":
    prob, exp_samples, uniform_samples = simulate_probability()
    print(f"Estimated Probability: {prob:.5f}")

    # Print the maximum value generated in exp_samples
    max_exp_value = np.max(exp_samples)
    print(f"Maximum value in exp_samples: {max_exp_value:.5f}")


    # Plot histograms of the two distributions
    plt.figure(figsize=(10,5))
    plt.hist(exp_samples, bins=1000, alpha=0.6, color='blue', label='Exponential (λ=1)', density=True)
    plt.hist(uniform_samples, bins=1000, alpha=0.6, color='orange', label='Uniform [0,5]', density=True)
    plt.xlabel("Value")
    plt.ylabel("Density")
    plt.title("Histograms of Exponential and Uniform Distributions")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Scatter plot of generated values
    plt.figure(figsize=(10,5))
    plt.scatter(range(len(exp_samples[:1000])), exp_samples[:1000], color='blue', alpha=0.5, label='Exponential Samples')
    plt.scatter(range(len(uniform_samples[:1000])), uniform_samples[:1000], color='orange', alpha=0.5, label='Uniform Samples')
    plt.xlabel("Sample Index")
    plt.ylabel("Value")
    plt.title("Scatter Plot of Generated Samples")
    plt.legend()
    plt.grid(True)
    plt.show()