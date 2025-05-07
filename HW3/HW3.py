# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt
import csv

np.random.seed(34) # Reproducibility, change for a different random realization

# Load the data from the CSV file
time = []
measurements = []

file = open('/Users/davide/Desktop/Simulation Performance Evaluation/SPE_Project_uniTN/HW3/data_ex1_wt.csv', 'r')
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
plt.xlabel('Time [s]')
plt.ylabel('Measurement')
plt.grid(visible=True)
plt.show()

# Trend estimation to the least squared error with a polynomial function
degrees = range(1, 10)
mse_values = []

for m in degrees:
    _, residuals, *_ = np.polyfit(time, measurements, deg=m, full=True) # Residuals is the sum of squared residuals of the least squares fit (done by the polyfit function)
    mse_values.append(residuals[0] / len(time)) # Mean squared error for the polynomial fit of the trend with degree m

plt.figure(figsize=(10, 6))
plt.plot(degrees, mse_values, 'o-')
plt.xlabel('m')
plt.ylabel('MSE')
plt.grid(visible=True)
plt.show()

m = 4 # By inspecting the previous plot
b = np.polyfit(time, measurements, deg=m)
b = np.flip(b) # polyfit returns the coefficients in higher power first order
#trend = np.polyval(b, time) 
trend = []
for i in range(len(time)):
    value = 0
    for j in range(m+1):
        value += b[j] * (time[i] ** j)
    trend.append(value)

plt.figure(figsize=(10, 6))
plt.scatter(time, measurements, alpha=0.5, label='Data')
plt.plot(time, trend, 'r-', linewidth=2, label=f'Polynomial fit of the trend (m={m})')
plt.xlabel('Time [s]')
plt.ylabel('Measurement')
plt.grid(visible=True)
plt.legend()
plt.show()

# Detrended data
detrended_data = measurements - trend

plt.figure(figsize=(10, 6))
plt.hist(detrended_data, bins=100, density=True)
plt.xlabel('x')
plt.ylabel('Density')
plt.grid(visible=True)
plt.show()  
