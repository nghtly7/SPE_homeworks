# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as st

np.random.seed(42) # Reproducibility, change for a different random realization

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


# Plot the theoretical pdf and the samples histogram (for this remember to set the n to 1e6)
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
def mean_ci(data, confidence):
    n_data = len(data)
    mean = np.mean(data)
    nu = st.norm.ppf((1+confidence)/2)
    semi_interval = nu * np.std(data) / np.sqrt(n_data)
    return mean - semi_interval, mean + semi_interval

# Traditional formula for the CI of the q-quantile
def quantile_ci(data, q, confidence):
    n_data = len(data)
    order_statistic = np.sort(data)
    nu = st.norm.ppf((1+confidence)/2)
    j = int(np.floor(n_data*q-nu*np.sqrt(n_data*q*(1-q))))
    k = int(np.ceil(n_data*q-nu*np.sqrt(n_data*q*(1-q)))+1)
    return order_statistic[j], order_statistic[k]


first_200 = samples[:200]

interval_mean = mean_ci(first_200, 0.95)
interval_median = quantile_ci(first_200, 0.5, 0.95)
interval_09quantile = quantile_ci(first_200, 0.9, 0.95)

print("\nConfidence Intervals with theoretical formulas")
print(f"Mean: {np.mean(first_200):.4f}, 95% CI: [{interval_mean[0]:.4f}, {interval_mean[1]:.4f}]")
print(f"Median: {np.median(first_200):.4f}, 95% CI: [{interval_median[0]:.4f}, {interval_median[1]:.4f}]")
print(f"0.9-Quantile: {np.quantile(first_200, 0.9):.4f}, 95% CI: [{interval_09quantile[0]:.4f}, {interval_09quantile[1]:.4f}]")



