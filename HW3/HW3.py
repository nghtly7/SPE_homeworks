# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as st
import csv

np.random.seed(76) # Reproducibility, change for a different random realization

# Load the data
time = []
measurements = []

file = open('/Users/davide/Desktop/Simulation Performance Evaluation/SPE_Project_uniTN/HW3/data_ex1_wt.csv', 'r') # Modify this line with your local data file directory
csv_reader = csv.reader(file)

for row in csv_reader:
    time.append(float(row[0]))
    measurements.append(float(row[1]))

file.close()

time = np.array(time)
measurements = np.array(measurements)

# Scatter plot of the data
plt.figure(figsize=(10, 6))
plt.scatter(time, measurements, alpha=0.5)
plt.xlabel('t [s]')
plt.ylabel('x (Measurements data)')
plt.grid(visible=True)
plt.show(block=False)

# Trend estimation to the least squared error with a polynomial function

def least_squares_polynomial_fit(x, y, m): # Notation of the slides, in the report we slightly change the notation
    n = len(x)

    # Vandermonde's matrix
    A_matrix = np.zeros((n, m + 1)) # m is max degree, but we start from f_0(x) = 1, so we have a basis of m+1 functions (polynomial)
    for i in range(n):
        for j in range(m + 1):
            A_matrix[i, j] = x[i] ** j 

    # Solve the normal equations: b = (A^T A)^-1 A^T y  
    b = (np.linalg.inv(A_matrix.T @ A_matrix)) @ (A_matrix.T @ y) 

    # Compute other values to return
    trend = A_matrix @ b
    errors = np.abs(trend - y)
    squared_errors = errors ** 2
    residual = np.sum(squared_errors)
    mse = np.mean(squared_errors) # MSE = residual / n

    return b, trend, residual, mse
    

degrees = range(1, 10)
mse_values = []

for m in degrees:
    _, _, _, mse = least_squares_polynomial_fit(time, measurements, m) # For now return only the MSE for each polynomial degree m
    mse_values.append(mse)


plt.figure(figsize=(10, 6))
plt.plot(degrees, mse_values, 'o-')
plt.xlabel('m')
plt.ylabel('MSE')
plt.grid(visible=True)
plt.show(block=False)
# By inspecting the plot, powers up to 4 is also ok


m = 5
b, trend, residual, mse = least_squares_polynomial_fit(time, measurements, m)

plt.figure(figsize=(10, 6))
plt.scatter(time, measurements, alpha=0.5, label='Data')
plt.plot(time, trend, 'r-', linewidth=2, label=f'Polynomial fit of the trend (m={m})')
plt.xlabel('t [s]')
plt.ylabel('x (Measurements data)')
plt.grid(visible=True)
plt.legend()
plt.show(block=False)

# Detrended data

detrended_data = measurements - trend

plt.figure(figsize=(10, 6))
plt.hist(detrended_data, bins=100, density=True)
plt.xlabel('x (Detrended data)')
plt.ylabel('f(x)')
plt.grid(visible=True)
plt.show(block=False)  

# Expectation-Maximization algorithm for Mixture of Gaussians model

def expectation_maximization_MOG_fit(dataset, n_gaussians, max_iterations, convergence_factor):
    n = len(dataset)
    priors = np.ones(n_gaussians) / n_gaussians # Initial assumption of equiprobability for the 3 Gaussians
    means = np.random.choice(dataset, size=n_gaussians, replace=False) # Place each gaussian centered in a random sample of the dataset
    variances = np.ones(n_gaussians) * np.var(dataset) # Initialize variance of each gaussian as the variance of the dataset
    
    log_likelihood_previous = 0
    iter = 0

    for _ in range(max_iterations): # Avoid infinite loops
        iter += 1

        # E-step
        posterior_probabilities = np.zeros((n, n_gaussians)) # Rows = samples, Columns = Gaussian components

        # WORKS BUT ITS TOO SLOW (bad optimization bcs of nested cicles over n)
        #for i in range(n):
            #for j in range(n_gaussians):
                #posterior_probabilities[i, j] = priors[j] * st.norm.pdf(dataset[i], means[j], np.sqrt(variances[j])) # Numerator of the Bayes formula to compute the posteriors that each data come from each gaussian component
            #sample_probability = np.sum(posterior_probabilities[i, :]) # Total probability of the sample i, with the total prob law summing over the posteriors in respect to the all gaussian components (denumerator of the Bayes formula)
            #posterior_probabilities[i, :] /= sample_probability 

        for i in range(n_gaussians):
            posterior_probabilities[:, i] = priors[i] * st.norm.pdf(dataset, means[i], np.sqrt(variances[i])) # Numerator of the Bayes formula to compute the posteriors that each data come from each gaussian component
        sample_probabilities = np.sum(posterior_probabilities, axis=1) # Total probability of the samples, with the total prob law summing over the posteriors in respect to the all gaussian components (denumerator of the Bayes formula)
        posterior_probabilities /= sample_probabilities[:, np.newaxis]

        # M-step
        for i in range(n_gaussians):
            priors[i] = np.mean(posterior_probabilities[:, i]) 
            means[i] = np.sum(posterior_probabilities[:, i] * dataset) / np.sum(posterior_probabilities[:, i]) 
            variances[i] = np.sum(posterior_probabilities[:, i] * (dataset - means[i]) ** 2) / np.sum(posterior_probabilities[:, i]) 

        # Log-likelihood convergence 
        log_likelihood_current = np.sum(np.log(np.sum([priors[i] * st.norm.pdf(dataset, means[i], np.sqrt(variances[i])) for i in range(n_gaussians)], axis=0))) # Explicit formula on report
        if np.abs(log_likelihood_current - log_likelihood_previous) < convergence_factor:
            break
        log_likelihood_previous = log_likelihood_current

    return priors, means, variances, iter, log_likelihood_current # The last parameter returned is the MAXIMIZED log likelihood


n_components = 3
weights, means, variances, iter, _ = expectation_maximization_MOG_fit(detrended_data, n_components, 2000, 1e-6)

print(f"\nMixture of Gaussians parameters estimated with the EM algorithm ({iter} iterations):")
for i in range(n_components):
    print(f"Gaussian component {i+1}:, weight = {weights[i]:.3f}, mean = {means[i]:.3f}, variance = {variances[i]:.3f}")

# Plot the histogram with the fitted MOG
axis = np.linspace(min(detrended_data), max(detrended_data), 1000)

MOG_pdf = np.zeros(len(axis))
for i in range(n_components):
        MOG_pdf += weights[i] * st.norm.pdf(axis,means[i],np.sqrt(variances[i])) 

plt.figure(figsize=(12, 7))
plt.hist(detrended_data, bins=100, density=True)
for i in range(n_components):
    plt.plot(axis, weights[i] * st.norm.pdf(axis,means[i],np.sqrt(variances[i])), label=f'Gaussian component {i+1}: μ={means[i]:.3f}, σ²={variances[i]:.3f}') # Plot the components already weighted
plt.plot(axis, MOG_pdf, 'k-', linewidth=2, label='MoG pdf')
plt.xlabel('x (Detrended data)')
plt.ylabel('f(x)')
plt.legend()
plt.grid(True)
plt.show(block=False)

# Algorithm to determine the best number of Gaussian componenets for a MOG fit

def BIC_method_MOG(dataset, max_components):
    bic_values = []
    for n_components in range(1, max_components + 1):
        _, _, _, _, log_likelihood = expectation_maximization_MOG_fit(dataset, n_components, 2000, 1e-6) # Care for computational time! Running EM algorithm until convergnece at each cycle
        k = n_components * 3 # Number of parameters of the MOG, 3 for each gaussian component (weight, mean, variance)
        bic = (-2 * log_likelihood) + (k * np.log(len(dataset)))
        bic_values.append(bic)
    optimal_n_components = np.argmin(bic_values) + 1
    return optimal_n_components, bic_values 
    
optimal_n_components, bic_values = BIC_method_MOG(detrended_data, 10) # Check only up to 10 (execute time already of ~ 1-2 minutes, going to 15 or 20 slows the script very much)

print(f"\nOptimal number of Gaussian components by the BIC method: {optimal_n_components}")

plt.figure(figsize=(12, 7))
plt.plot(range(1, len(bic_values) + 1), bic_values, 'o-')
plt.xlabel('N (Number of Gaussian components)')
plt.ylabel('BIC value')
plt.grid(True)
plt.show(block=False)


# Hold on all the figures opened, each in a different window
plt.show() 