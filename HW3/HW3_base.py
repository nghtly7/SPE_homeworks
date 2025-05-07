# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.mixture import GaussianMixture
import numpy.polynomial.polynomial as poly
from scipy.optimize import minimize

np.random.seed(34) # Reproducibility, change for a different random realization

# Load the data from the CSV file
data = np.loadtxt('/Users/davide/Desktop/Simulation Performance Evaluation/SPE_Project_uniTN/HW3/data_ex1_wt.csv', delimiter=',')
time = data[:, 0]
measurements = data[:, 1]

# 1. Draw a scatter plot and verify that there is a trend in the data
plt.figure(figsize=(10, 6))
plt.scatter(time, measurements, alpha=0.5)
plt.title('Scatter Plot of Measurements over Time')
plt.xlabel('Time (seconds)')
plt.ylabel('Measurement')
plt.grid(True, alpha=0.3)
plt.show()

# 2. Use least squares to estimate the coefficient of a polynomial trend function
# Try different polynomial degrees
degrees = range(1, 10)
mse_values = []

for degree in degrees:
    coeffs = poly.polyfit(time, measurements, degree)
    trend = poly.polyval(time, coeffs)
    mse = np.mean((measurements - trend) ** 2)
    mse_values.append(mse)

# Plot MSE vs polynomial degree
plt.figure(figsize=(10, 6))
plt.plot(degrees, mse_values, 'o-')
plt.title('MSE vs Polynomial Degree')
plt.xlabel('Polynomial Degree')
plt.ylabel('Mean Squared Error')
plt.grid(True, alpha=0.3)
plt.show()

# Based on the MSE plot, we can determine that degree 5 is sufficient
degree = 5
coeffs = poly.polyfit(time, measurements, degree)
trend = poly.polyval(time, coeffs)

# Plot the data with the trend line
plt.figure(figsize=(10, 6))
plt.scatter(time, measurements, alpha=0.5, label='Original Data')
plt.plot(time, trend, 'r-', linewidth=2, label=f'Polynomial Trend (degree={degree})')
plt.title('Data with Polynomial Trend')
plt.xlabel('Time (seconds)')
plt.ylabel('Measurement')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# 3. Remove the trend from the data and show the histogram
detrended_data = measurements - trend

plt.figure(figsize=(10, 6))
plt.hist(detrended_data, bins=50, density=True, alpha=0.7)
plt.title('Histogram of Detrended Data')
plt.xlabel('Detrended Measurement')
plt.ylabel('Density')
plt.grid(True, alpha=0.3)
plt.show()

# 4. Implement the Expectation-Maximization algorithm to fit a mixture of three Gaussian distributions

# Using scikit-learn's GaussianMixture for EM algorithm
n_components = 3
gmm = GaussianMixture(n_components=n_components, random_state=34)
gmm.fit(detrended_data.reshape(-1, 1))

# Get the parameters of the fitted Gaussian distributions
means = gmm.means_.flatten()
variances = gmm.covariances_.flatten()
weights = gmm.weights_

# Sort the components by mean for easier comparison
sorted_indices = np.argsort(means)
means = means[sorted_indices]
variances = variances[sorted_indices]
weights = weights[sorted_indices]

# Print the estimated parameters
print("\nEstimated Gaussian Mixture Parameters:")
for i in range(n_components):
    print(f"Gaussian distribution #{i+1}: μ = {means[i]:.2f}, σ² = {variances[i]:.2f}, weight = {weights[i]:.2f}")

# Compare with the given values
print("\nGiven Gaussian Mixture Parameters:")
print(f"Gaussian distribution #1: μ = -5, σ² = 3")
print(f"Gaussian distribution #2: μ = 0, σ² = 6")
print(f"Gaussian distribution #3: μ = 4, σ² = 1")

# Plot the histogram with the fitted Gaussian mixture
plt.figure(figsize=(12, 7))
plt.hist(detrended_data, bins=50, density=True, alpha=0.7, label='Detrended Data')

# Plot individual Gaussian components
x = np.linspace(min(detrended_data), max(detrended_data), 1000)
for i in range(n_components):
    plt.plot(x, weights[i] * stats.norm.pdf(x, means[i], np.sqrt(variances[i])), 
             label=f'Gaussian #{i+1}: μ={means[i]:.2f}, σ²={variances[i]:.2f}')

# Plot the overall mixture PDF
mixture_pdf = np.zeros_like(x)
for i in range(n_components):
    mixture_pdf += weights[i] * stats.norm.pdf(x, means[i], np.sqrt(variances[i]))
plt.plot(x, mixture_pdf, 'k-', linewidth=2, label='Gaussian Mixture PDF')

plt.title('Detrended Data with Fitted Gaussian Mixture')
plt.xlabel('Detrended Measurement')
plt.ylabel('Density')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Check for discrepancies between estimated and given parameters
print("\nDiscrepancies between estimated and given parameters:")
given_means = [-5, 0, 4]
given_variances = [3, 6, 1]

for i in range(n_components):
    mean_diff = abs(means[i] - given_means[i])
    var_diff = abs(variances[i] - given_variances[i])
    print(f"Gaussian #{i+1}: Mean diff = {mean_diff:.2f}, Variance diff = {var_diff:.2f}")

# 5. Facultative: Algorithm to determine the best number of Gaussian distributions

# Function to calculate BIC for different numbers of components
def calculate_bic(data, max_components=10):
    bic_values = []
    n_components_range = range(1, max_components + 1)
    
    for n_components in n_components_range:
        gmm = GaussianMixture(n_components=n_components, random_state=34)
        gmm.fit(data.reshape(-1, 1))
        bic_values.append(gmm.bic(data.reshape(-1, 1)))
    
    return n_components_range, bic_values

# Calculate BIC for different numbers of components
n_components_range, bic_values = calculate_bic(detrended_data)

# Plot BIC values
plt.figure(figsize=(10, 6))
plt.plot(n_components_range, bic_values, 'o-')
plt.title('BIC vs Number of Gaussian Components')
plt.xlabel('Number of Components')
plt.ylabel('BIC Score (lower is better)')
plt.grid(True, alpha=0.3)
plt.show()

# Find the optimal number of components (minimum BIC)
optimal_n_components = n_components_range[np.argmin(bic_values)]
print(f"\nOptimal number of Gaussian components based on BIC: {optimal_n_components}")

# Verify with AIC as well
aic_values = []
for n_components in n_components_range:
    gmm = GaussianMixture(n_components=n_components, random_state=34)
    gmm.fit(detrended_data.reshape(-1, 1))
    aic_values.append(gmm.aic(data.reshape(-1, 1)))

plt.figure(figsize=(10, 6))
plt.plot(n_components_range, aic_values, 'o-')
plt.title('AIC vs Number of Gaussian Components')
plt.xlabel('Number of Components')
plt.ylabel('AIC Score (lower is better)')
plt.grid(True, alpha=0.3)
plt.show()

optimal_n_components_aic = n_components_range[np.argmin(aic_values)]
print(f"Optimal number of Gaussian components based on AIC: {optimal_n_components_aic}")

# If both BIC and AIC suggest 3 components, we have strong evidence that 3 is the optimal number
if optimal_n_components == 3 and optimal_n_components_aic == 3:
    print("Both BIC and AIC confirm that 3 is the optimal number of Gaussian components.")