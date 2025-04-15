# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import time

# Set random seed for reproducibility
np.random.seed(42)

# Define the PDF function
def pdf(x, A=8.8480182):
    """The weird PDF: f(x) = (1/A) * x^2 * sin^2(pi*x) for -3 <= x <= 3"""
    if np.isscalar(x):
        if x < -3 or x > 3:
            return 0
        return (1/A) * x**2 * np.sin(np.pi*x)**2
    else:
        result = np.zeros_like(x, dtype=float)
        mask = (x >= -3) & (x <= 3)
        result[mask] = (1/A) * x[mask]**2 * np.sin(np.pi*x[mask])**2
        return result

# Find the maximum value of the PDF for rejection sampling
def find_max_pdf():
    x_values = np.linspace(-3, 3, 10000)
    y_values = pdf(x_values)
    return np.max(y_values)

max_pdf_value = find_max_pdf()
print(f"Maximum PDF value: {max_pdf_value:.6f}")

# Rejection sampling function
def rejection_sampling(n_samples):
    samples = []
    attempts = 0
    
    start_time = time.time()
    
    while len(samples) < n_samples:
        # Generate uniform random values for x and y
        x = np.random.uniform(-3, 3)
        y = np.random.uniform(0, max_pdf_value)
        
        # Accept or reject based on the PDF
        if y <= pdf(x):
            samples.append(x)
        
        attempts += 1
        
        # Print progress every 100,000 attempts
        if attempts % 100000 == 0:
            print(f"Progress: {len(samples)}/{n_samples} samples generated ({attempts} attempts)")
    
    end_time = time.time()
    
    acceptance_rate = n_samples / attempts
    print(f"Acceptance rate: {acceptance_rate:.4f}")
    print(f"Time taken: {end_time - start_time:.2f} seconds")
    
    return np.array(samples)

# 1. Generate samples using rejection sampling
n_samples = 20000
print(f"Generating {n_samples} samples using rejection sampling...")
samples = rejection_sampling(n_samples)

# 2. Plot the empirical PDF vs theoretical PDF
plt.figure(figsize=(12, 6))

# Histogram of samples
plt.subplot(1, 2, 1)
hist, bins, _ = plt.hist(samples, bins=50, density=True, alpha=0.7, label='Empirical PDF')

# Theoretical PDF
x_range = np.linspace(-3, 3, 1000)
plt.plot(x_range, pdf(x_range), 'r-', label='Theoretical PDF')
plt.title('Empirical vs Theoretical PDF')
plt.xlabel('x')
plt.ylabel('Density')
plt.legend()

# Q-Q plot
plt.subplot(1, 2, 2)
# Sort the samples for the empirical CDF
sorted_samples = np.sort(samples)
# Calculate empirical CDF points
p = np.linspace(0, 1, len(sorted_samples))

# Calculate theoretical quantiles
# This is an approximation since we don't have a closed-form inverse CDF
x_theoretical = np.linspace(-3, 3, 1000)
cdf_theoretical = np.cumsum(pdf(x_theoretical)) * (6 / 1000)  # Normalize by range/bins
cdf_theoretical = cdf_theoretical / cdf_theoretical[-1]  # Ensure it ends at 1

# Interpolate to get theoretical quantiles
from scipy.interpolate import interp1d
inverse_cdf = interp1d(cdf_theoretical, x_theoretical, bounds_error=False, fill_value=(-3, 3))
theoretical_quantiles = inverse_cdf(p)

plt.scatter(theoretical_quantiles, sorted_samples, alpha=0.5)
plt.plot([-3, 3], [-3, 3], 'r--')
plt.title('Q-Q Plot')
plt.xlabel('Theoretical Quantiles')
plt.ylabel('Sample Quantiles')

plt.tight_layout()
plt.savefig('/Users/davide/Desktop/Simulation Performance Evaluation/SPE_Project_uniTN/HW2/pdf_comparison.png')
plt.show()

# 3. Confidence intervals for the first 200 samples
first_200 = samples[:200]

# Function to calculate confidence intervals using the normal approximation
def calculate_ci_normal(data, confidence=0.95):
    n = len(data)
    mean = np.mean(data)
    std_err = stats.sem(data)
    h = std_err * stats.t.ppf((1 + confidence) / 2, n - 1)
    return mean - h, mean + h

# Function to calculate confidence interval for the median
def calculate_ci_median(data, confidence=0.95):
    n = len(data)
    sorted_data = np.sort(data)
    alpha = 1 - confidence
    j = int(np.floor(n/2 - np.sqrt(n)/2 * stats.norm.ppf(1-alpha/2)))
    k = int(np.ceil(n/2 + np.sqrt(n)/2 * stats.norm.ppf(1-alpha/2)))
    return sorted_data[j], sorted_data[k-1]

# Function to calculate confidence interval for a quantile
def calculate_ci_quantile(data, q=0.9, confidence=0.95):
    n = len(data)
    sorted_data = np.sort(data)
    alpha = 1 - confidence
    j = int(np.floor(n*q - np.sqrt(n*q*(1-q)) * stats.norm.ppf(1-alpha/2)))
    k = int(np.ceil(n*q + np.sqrt(n*q*(1-q)) * stats.norm.ppf(1-alpha/2)))
    if j < 0: j = 0
    if k > n: k = n
    return sorted_data[j], sorted_data[k-1]

# Calculate confidence intervals using normal approximation
mean_ci = calculate_ci_normal(first_200)
median_ci = calculate_ci_median(first_200)
quantile_ci = calculate_ci_quantile(first_200, q=0.9)

print("\nConfidence Intervals (Normal Approximation):")
print(f"Mean: {np.mean(first_200):.4f}, 95% CI: [{mean_ci[0]:.4f}, {mean_ci[1]:.4f}]")
print(f"Median: {np.median(first_200):.4f}, 95% CI: [{median_ci[0]:.4f}, {median_ci[1]:.4f}]")
print(f"0.9-Quantile: {np.quantile(first_200, 0.9):.4f}, 95% CI: [{quantile_ci[0]:.4f}, {quantile_ci[1]:.4f}]")

# Bootstrap confidence intervals
def bootstrap_ci(data, statistic, n_bootstrap=1000, confidence=0.95):
    bootstrap_stats = []
    for _ in range(n_bootstrap):
        bootstrap_sample = np.random.choice(data, size=len(data), replace=True)
        bootstrap_stats.append(statistic(bootstrap_sample))
    
    # Calculate percentile confidence interval
    lower = np.percentile(bootstrap_stats, (1 - confidence) * 100 / 2)
    upper = np.percentile(bootstrap_stats, 100 - (1 - confidence) * 100 / 2)
    return lower, upper

# Calculate bootstrap confidence intervals
mean_bootstrap_ci = bootstrap_ci(first_200, np.mean)
median_bootstrap_ci = bootstrap_ci(first_200, np.median)
quantile_bootstrap_ci = bootstrap_ci(first_200, lambda x: np.quantile(x, 0.9))

print("\nBootstrap Confidence Intervals:")
print(f"Mean: {np.mean(first_200):.4f}, 95% CI: [{mean_bootstrap_ci[0]:.4f}, {mean_bootstrap_ci[1]:.4f}]")
print(f"Median: {np.median(first_200):.4f}, 95% CI: [{median_bootstrap_ci[0]:.4f}, {median_bootstrap_ci[1]:.4f}]")
print(f"0.9-Quantile: {np.quantile(first_200, 0.9):.4f}, 95% CI: [{quantile_bootstrap_ci[0]:.4f}, {quantile_bootstrap_ci[1]:.4f}]")

# 4. Subdivide the 20000 variates into 100 disjoint sets
subsets = np.array_split(samples, 100)
subset_means = [np.mean(subset) for subset in subsets]
subset_cis = [calculate_ci_normal(subset) for subset in subsets]

# Calculate the true mean of the distribution (theoretical)
def true_mean():
    # Numerical integration to find the mean of the PDF
    x = np.linspace(-3, 3, 10000)
    y = pdf(x) * x
    return np.trapz(y, x)

true_mean_value = true_mean()
print(f"\nTrue mean of the distribution: {true_mean_value:.6f}")

# Count how many confidence intervals contain the true mean
contains_true_mean = sum(1 for ci in subset_cis if ci[0] <= true_mean_value <= ci[1])
print(f"Number of confidence intervals containing the true mean: {contains_true_mean} out of 100")
print(f"Percentage: {contains_true_mean}%")

# Plot the confidence intervals
plt.figure(figsize=(15, 6))
for i, (ci_low, ci_high) in enumerate(subset_cis):
    contains = ci_low <= true_mean_value <= ci_high
    color = 'green' if contains else 'red'
    plt.plot([i, i], [ci_low, ci_high], color=color, alpha=0.7)
    plt.plot(i, subset_means[i], 'o', color='blue', markersize=3)

plt.axhline(y=true_mean_value, color='black', linestyle='--', label='True Mean')
plt.xlabel('Subset Index')
plt.ylabel('Mean Value')
plt.title('95% Confidence Intervals for 100 Subsets')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('/Users/davide/Desktop/Simulation Performance Evaluation/SPE_Project_uniTN/HW2/confidence_intervals.png')
plt.show()

