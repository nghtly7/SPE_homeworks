# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt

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
#n = int(1e6) # 1 million to plot the histogram
n = int(20000) # for the exercise 

samples = np.zeros(n)
c = M*6

for i in range(n):
        flag = bool(False)
        while flag == False:
            candidate = np.random.uniform(-3, 3)
            u = np.random.uniform(0, 1)
            if u <= (6/c)*pdf(candidate):
                samples[i] = candidate
                flag = True


# Plot the theoretical pdf and the samples histogram (for this remember to set the n to 1e6)
plt.figure(figsize=(12, 7))
plt.plot(axis, pdf_plot, 'r-', linewidth=2, label='$f(x) = \\frac{1}{A} x^2 \\sin^2(\\pi x)$')
plt.hist(samples, bins=100, density=True, alpha=0.7, color='blue', label='Histogram')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()



