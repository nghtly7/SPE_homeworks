# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Set random seed for reproducibility
np.random.seed(42)

# Parameters
lambda_rate = 10  # Rate parameter for Poisson process
T = 100           # Time interval [0, T]
num_experiments = 1000  # Number of experiments to run

# Expected number of arrivals in interval [0, T]
expected_N = lambda_rate * T

# Method 1: Generate arrival times by drawing N points uniformly in [0, T]
arrivalsList_m1 = []
interarrivalsList_m1 = []
    
for _ in range(num_experiments):
    # Generate N from Poisson distribution with mean lambda*T
    N = np.random.poisson(lambda_rate * T)
        
    # Generate N uniform arrival times in [0, T]
    arrivals_m1 = np.random.uniform(0, T, N)
    arrivals_m1.sort()  # Sort to get chronological order
        
    # Calculate inter-arrival times
    interarrivals_m1 = np.diff(arrivals_m1)
        
    arrivalsList_m1.append(arrivals_m1)
    if len(interarrivals_m1) > 0:
        interarrivalsList_m1.extend(interarrivals_m1)

# Method 2: Generate arrival times using exponential inter-arrival times
arrivalsList_m2 = []
interarrivalsList_m2 = []
    
for _ in range(num_experiments):
    arrivals_m2 = []
    current_time = 0
        
    # Generate arrivals until we exceed T
    while current_time < T:
        # Generate exponential inter-arrival time
        interarrivals_m2 = np.random.exponential(1 / lambda_rate)
        current_time += interarrivals_m2
            
        # Only add arrival if it's within [0, T]
        if current_time <= T:
            arrivals_m2.append(current_time)
        
    # Calculate inter-arrival times
    interarrivals_m2 = np.diff(np.insert(arrivals_m2, 0, 0))
        
    arrivalsList_m2.append(np.array(arrivals_m2))
    interarrivalsList_m2.extend(interarrivals_m2[1:])  # Skip the first one (from 0)

# Flatten arrival times for analysis
flat_arrivals_m1 = np.concatenate([arr for arr in arrivalsList_m1 if len(arr) > 0])
flat_arrivals_m2 = np.concatenate([arr for arr in arrivalsList_m2 if len(arr) > 0])

# Normalize arrival times to [0, 1] for uniformity test
normalized_arrivals_m1 = flat_arrivals_m1 / T
normalized_arrivals_m2 = flat_arrivals_m2 / T

# Create figure for plotting
plt.figure(figsize=(15, 10))

# Plot 1: Histogram of inter-arrival times from Method 1
plt.subplot(2, 2, 1)
plt.hist(interarrivalsList_m1, bins=50, density=True, alpha=0.7, label='Method 1 Inter-arrivals')
x = np.linspace(0, max(interarrivalsList_m1), 1000)
plt.plot(x, lambda_rate * np.exp(-lambda_rate * x), 'r-', label='Exponential PDF')
plt.title('Inter-arrival Times Distribution (Method 1)')
plt.xlabel('Inter-arrival Time')
plt.ylabel('Density')
plt.legend()

# Plot 2: Histogram of arrival times from Method 2
plt.subplot(2, 2, 2)
plt.hist(normalized_arrivals_m2, bins=50, density=True, alpha=0.7, label='Method 2 Arrivals')
plt.plot([0, 1], [1, 1], 'r-', label='Uniform PDF')
plt.title('Arrival Times Distribution (Method 2)')
plt.xlabel('Normalized Arrival Time (t/T)')
plt.ylabel('Density')
plt.legend()

# Plot 3: Q-Q plot for Method 1 inter-arrivals vs Exponential
plt.subplot(2, 2, 3)
stats.probplot(interarrivalsList_m1, dist=stats.expon, sparams=(1/lambda_rate,), plot=plt)
plt.title('Q-Q Plot: Method 1 Inter-arrivals vs Exponential')

# Plot 4: Q-Q plot for Method 2 arrivals vs Uniform
plt.subplot(2, 2, 4)
stats.probplot(normalized_arrivals_m2, dist=stats.uniform, plot=plt)
plt.title('Q-Q Plot: Method 2 Arrivals vs Uniform')

plt.tight_layout()
plt.show()

# Statistical tests
# Kolmogorov-Smirnov test for Method 1 inter-arrivals (exponential)
ks_stat_m1, p_value_m1 = stats.kstest(interarrivalsList_m1, 'expon', args=(0, 1 / lambda_rate))
print(f"Method 1 - KS Test for inter-arrivals being exponential:")
print(f"KS statistic: {ks_stat_m1:.4f}, p-value: {p_value_m1:.4f}")
print(f"{'Exponential hypothesis accepted' if p_value_m1 > 0.05 else 'Exponential hypothesis rejected'}")

# Kolmogorov-Smirnov test for Method 2 arrivals (uniform)
ks_stat_m2, p_value_m2 = stats.kstest(normalized_arrivals_m2, 'uniform')
print(f"\nMethod 2 - KS Test for arrivals being uniform:")
print(f"KS statistic: {ks_stat_m2:.4f}, p-value: {p_value_m2:.4f}")
print(f"{'Uniform hypothesis accepted' if p_value_m2 > 0.05 else 'Uniform hypothesis rejected'}")

# Additional verification: average number of arrivals
avg_arrivals_m1 = np.mean([len(arr) for arr in arrivalsList_m1])
avg_arrivals_m2 = np.mean([len(arr) for arr in arrivalsList_m2])
print(f"\nAverage number of arrivals (Method 1): {avg_arrivals_m1:.2f}")
print(f"Average number of arrivals (Method 2): {avg_arrivals_m2:.2f}")
print(f"Expected number of arrivals (lambda*T): {expected_N}")
