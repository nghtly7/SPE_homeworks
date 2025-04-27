# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

np.random.seed(34)

# Parameters
lambda_rate = 20
T = 100
num_experiments = 2000
expected_N = lambda_rate * T


# Method 1: Generate arrival times by drawing N points uniformly in [0, T]
arrivalsList_m1 = []
interarrivalsList_m1 = []
    
for _ in range(num_experiments):
    N = np.random.poisson(lambda_rate * T)
    arrivals_m1 = np.random.uniform(0, T, N)               # Generate N uniform arrival times in [0,T]
    arrivals_m1.sort()                                          # Sort

    interarrivals_m1 = np.diff(arrivals_m1)                     # Calculate inter-arrival times
        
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
        interarrivals_m2 = np.random.exponential(1 / lambda_rate)           # Generate exponential inter-arrival time
        current_time += interarrivals_m2

        if current_time <= T:
            arrivals_m2.append(current_time)                                # Only add arrival if it's within [0, T]

    interarrivals_m2 = np.diff(np.insert(arrivals_m2, 0, 0))     # Calculate inter-arrival times
        
    arrivalsList_m2.append(np.array(arrivals_m2))
    interarrivalsList_m2.extend(interarrivals_m2[1:])  # Skip the first one (from 0)

# Flatten arrival times for analysis
flat_arrivals_m1 = np.concatenate([arr for arr in arrivalsList_m1 if len(arr) > 0])
flat_arrivals_m2 = np.concatenate([arr for arr in arrivalsList_m2 if len(arr) > 0])

# Normalize arrival times for uniformity test
normalized_arrivals_m1 = flat_arrivals_m1 / T
normalized_arrivals_m2 = flat_arrivals_m2 / T

# Plt 1: Method 1 - Interarrival times
plt.figure(figsize=(10,6))
plt.hist(interarrivalsList_m1, bins=500, density=True, alpha=0.6, color='blue', label='Inter-arrivals (Method 1)')
x = np.linspace(0, np.max(interarrivalsList_m1), 1000)
plt.plot(x, lambda_rate*np.exp(-lambda_rate*x), 'r-', linewidth=1, label='Theoretical Exponential PDF')
plt.title('Inter-arrival Time Distribution (Method 1)')
plt.xlabel('Inter-arrival time')
plt.ylabel('Density')
plt.legend()
plt.grid(True)
plt.show()

# Plt 2: Method 2 - Normalized arrival times
plt.figure(figsize=(10,6))
plt.hist(normalized_arrivals_m2, bins=500, density=True, alpha=0.6, color='orange', label='Normalized arrivals (Method 2)')
y = np.linspace(0, 1, 1000)
plt.plot(y, np.ones_like(y), 'r-', linewidth=1, label='Theoretical Uniform PDF')
plt.title('Normalized Arrival Times Distribution (Method 2)')
plt.xlabel('Normalized arrival time')
plt.ylabel('Density')
plt.legend()
plt.grid(True)
plt.show()

# Statistical tests
# Kolmogorov-Smirnov test for Method 1
ks_stat_m1, p_value_m1 = stats.kstest(interarrivalsList_m1, 'expon', args=(0, 1 / lambda_rate))
print(f"Method 1 - KS Test for inter-arrivals being exponential:")
print(f"KS statistic: {ks_stat_m1:.4f}, p-value: {p_value_m1:.4f}")
print(f"{'Exponential hypothesis accepted' if p_value_m1 > 0.05 else 'Exponential hypothesis rejected'}")

# Kolmogorov-Smirnov test for Method 2
ks_stat_m2, p_value_m2 = stats.kstest(normalized_arrivals_m2, 'uniform')
print(f"\nMethod 2 - KS Test for arrivals being uniform:")
print(f"KS statistic: {ks_stat_m2:.4f}, p-value: {p_value_m2:.4f}")
print(f"{'Uniform hypothesis accepted' if p_value_m2 > 0.05 else 'Uniform hypothesis rejected'}")
