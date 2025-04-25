# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as st

np.random.seed(62) # Reproducibility, change for a different random realization

# Theoretical pdf
A = 8.8480182 # Constant

def pdf(x): # x should be a float
    if x < -3 or x > 3:
            return 0
    else:
        return (1/A) * x**2 * np.sin(np.pi*x)**2


axis = np.linspace(-3, 3, 10000)
pdf_plot = np.zeros(len(axis))
for i in range(len(axis)):
    pdf_plot[i] = pdf(axis[i])

M = np.max(pdf_plot)
#print(f"\nM = {M}\n")

# Rejection Method Algorithm with g(x) uniform on [-3, 3]

#n = int(1e6) # 1 million samples to plot the histogram
n = int(2e4) # 20000 samples for the exercise point 3 and 4

samples = np.zeros(n)
c = M*6

for i in range(n):
        accepted = bool(False)
        while accepted == False:
            candidate = np.random.uniform(-3, 3)
            u = np.random.uniform(0, 1)
            if u <= (6/c)*pdf(candidate):
                samples[i] = candidate
                accepted = True


# Plot the theoretical pdf and the samples histogram (for this remember to set the n to 1 million)
plt.figure(figsize=(12, 7))
plt.plot(axis, pdf_plot, 'r-', linewidth=2, label='$f(x) = \\frac{1}{A} x^2 \\sin^2(\\pi x)$')
plt.hist(samples, bins=100, density=True, alpha=0.7, color='blue', label='Histogram')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()


# Mean, median, 0.9 quantile and 95% CI

# Traditional formula for the CI of the mean
def mean_ci(dataset, confidence):
    n_set = len(dataset)
    mean = np.mean(dataset)
    nu = st.norm.ppf((1+confidence)/2)
    semi_interval = nu * np.std(dataset) / np.sqrt(n_set)
    return mean - semi_interval, mean + semi_interval

# Traditional formula for the CI of the q-quantile (q=0.5 -> median)
def quantile_ci(dataset, q, confidence):
    n_set = len(dataset)
    order_statistic = np.sort(dataset)
    nu = st.norm.ppf((1+confidence)/2)
    j = int(np.floor(n_set*q-nu*np.sqrt(n_set*q*(1-q))))
    k = int(np.ceil(n_set*q+nu*np.sqrt(n_set*q*(1-q)))+1)
    return order_statistic[j], order_statistic[k]

# Bootstrap formula for the CI of any statistic (implemented mean, median, 0.9-quantile)
def bootstrap_ci(dataset, statistic, r0, confidence): # r0 is algorithm accuracy parameter (from LeBoudec pag 36)
    R = int(np.ceil(2*r0/(1-confidence))-1)
    statistic_vector = np.zeros(R)
    for i in range(R):
        bootstrap = np.random.choice(dataset, size=len(dataset), replace=True)
        if statistic == "mean":
            statistic_vector[i] = np.mean(bootstrap)
        elif statistic == "median":
            statistic_vector[i] = np.median(bootstrap)
        elif statistic == "0.9-quantile":
            statistic_vector[i] = np.quantile(bootstrap, 0.9)
        else:
            print("Error: statistic not recognized")
            return "Error"
        h = int((1-confidence)*R/2) # Example: with confidence 90%, i set h = 5% of R
    statistic_vector = np.sort(statistic_vector)
    return statistic_vector[h], statistic_vector[R-h]


first_200 = samples[0:200] 

interval_mean = mean_ci(first_200, 0.95)
bootstrap_interval_mean = bootstrap_ci(first_200, "mean", 1000, 0.95)
interval_median = quantile_ci(first_200, 0.5, 0.95)
bootstrap_interval_median = bootstrap_ci(first_200, "median", 1000, 0.95)
interval_09quantile = quantile_ci(first_200, 0.9, 0.95)
bootstrap_interval_09quantile = bootstrap_ci(first_200, "0.9-quantile", 1000, 0.95)

print("\nStatistic of the first 200 variates extracted from the distribution")
print(f"Mean: {np.mean(first_200):.4f}, 95% CI: [{interval_mean[0]:.4f}, {interval_mean[1]:.4f}], 95% CI with bootstrap: [{bootstrap_interval_mean[0]:.4f}, {bootstrap_interval_mean[1]:.4f}]")
print(f"Median: {np.median(first_200):.4f}, 95% CI: [{interval_median[0]:.4f}, {interval_median[1]:.4f}], 95% CI with bootstrap: [{bootstrap_interval_median[0]:.4f}, {bootstrap_interval_median[1]:.4f}]")
print(f"0.9-Quantile: {np.quantile(first_200, 0.9):.4f}, 95% CI: [{interval_09quantile[0]:.4f}, {interval_09quantile[1]:.4f}], 95% CI with bootstrap: [{bootstrap_interval_09quantile[0]:.4f}, {bootstrap_interval_09quantile[1]:.4f}]")

# Intervals that contains the true mean

true_mean = 0

count = int(0)
for i in range(100):
    subset = samples[200*i:200*(i+1)] # Start index included, end index 200 excluded (0-199, 200-399, ...)
    interval_mean_subset = mean_ci(subset, 0.95)
    if true_mean >= interval_mean_subset[0] and true_mean <= interval_mean_subset[1]:
        count += 1
    
print(f"\nIntervals (with confidence 95%) that contains the true mean of the distriubtion: {count} out of 100 total subsets (disjointed and of cardinality 200).")