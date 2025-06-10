# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
from HW4_EX1 import discrete_event_simulator_MM1

def naive_estimator(traversal_times):

    mean_traversal = np.mean(traversal_times)
    variance_traversal = np.var(traversal_times, ddof=1)
    
    return mean_traversal, variance_traversal


def control_variate_estimator(traversal_times, queue_lengths_at_arrival, utilization_factor):
    
    x = np.array(traversal_times)  # Metric we want to compute the mean of
    y = np.array(queue_lengths_at_arrival)  # Control variate -> queue lengths at arrival
    n = len(x) # Always equal also to len(y) from how we built the simulator

    # Theoretical expected value of control variable -> E[queue length] = rho^2 / (1 - rho) for MM1 queue - from queing theory
    mu_y = (utilization_factor**2) / (1 - utilization_factor)
    
    x_sample_mean = np.mean(x)
    y_sample_mean = np.mean(y)
    
    #cov_xy = np.cov(x, y)[0, 1]
    cov_xy = 0
    for i in range(n):
        cov_xy += (x[i] - x_sample_mean) * (y[i] - y_sample_mean)
    cov_xy = cov_xy / (n -1)

    var_y = 0
    for i in range(n):
        var_y += (y[i] - y_sample_mean)**2
    var_y = var_y / (n - 1)

    var_x = 0
    for i in range(n):
        var_x += (x[i] - x_sample_mean)**2
    var_x = var_x / (n - 1)
    
    if var_y > 0:
        c_optimal = -cov_xy / var_y
    else:
        c_optimal = 0
    
    # Control variate estimator E[X + c(Y - mu_Y)] = E[X] + c E[Y] - c mu_Y
    cv_estimator = x_sample_mean + c_optimal * (y_sample_mean - mu_y)
    
    # Variance of control variate estimator
    if var_y > 0:
        cv_estimator_variance = var_x - (cov_xy**2) / var_y
    else:
        cv_estimator_variance = var_x
    
    # Variance reduction factor
    corr_xy = cov_xy / np.sqrt(var_x * var_y)
    variance_reduction =  1 - (corr_xy**2)
    variance_reduction_factor = 1 / variance_reduction
    
    return cv_estimator, cv_estimator_variance, variance_reduction_factor


def post_stratification_estimator(traversal_times, queue_lengths_at_arrival):
    x = np.array(traversal_times) # Metric we want to compute the mean of
    queue_lengths_at_arrival = np.array(queue_lengths_at_arrival)
    n = len(x)
    stratums = np.arange(0, np.max(queue_lengths_at_arrival)+1, 1, dtype=int)
    
    stratum_means = []
    stratum_variances = []
    stratum_prob_estimation = []

    for i in range(len(stratums)):
        mask = (queue_lengths_at_arrival == i) 
        stratum_samples = x[mask]
        stratum_count = len(stratum_samples)
        stratum_prob_estimation.append(stratum_count / n)
        if stratum_count > 1:
            stratum_means.append(np.mean(stratum_samples))
            stratum_variances.append(np.var(stratum_samples, ddof=1))
        elif stratum_count == 1:
            stratum_means.append(stratum_samples[0])
            stratum_variances.append(0)  # Only one sample in this stratum -> variance is 0
        else:
            stratum_means.append(0)
            stratum_variances.append(0)
    
    # Post-stratified
    ps_estimator = 0
    ps_estimator_variance = 0
    
    for i in range(len(stratums)):
        ps_estimator += (stratum_prob_estimation[i] * stratum_means[i])
        ps_estimator_variance += (stratum_prob_estimation[i]**2 * (stratum_variances[i]))

    return ps_estimator, ps_estimator_variance


utilization_factors = [0.5, 0.75, 0.9]
truncation_times = [500, 2000, 2000]


print(f"\nAVERAGE TRAVERSAL TIME - VARIANCE REDUCTION\n")
print("-" * 100)

for i in range(len(utilization_factors)):
    rho = utilization_factors[i]
    arrival_rate = 10.0
    service_rate = arrival_rate / rho
    
    theoretical_avg_traversal_time = 1 / (service_rate - arrival_rate)

    simulation_time = 20000.0

    truncation_time = truncation_times[i] # We use the empirical values from EX1
    #truncation_time = 0

    # Variance reduction tecniques
    _, _, _, _, traversal_times, queue_lengths_at_arrival = discrete_event_simulator_MM1(arrival_rate, service_rate, simulation_time, truncation_time)

    naive_est, naive_est_variance = naive_estimator(traversal_times)
    cv_estimator, cv_estimator_variance, cv_variance_reduction_factor = control_variate_estimator(traversal_times, queue_lengths_at_arrival, rho)
    ps_estimator, ps_estimator_variance = post_stratification_estimator(traversal_times, queue_lengths_at_arrival)


    print(f"Arrival rate λ: {arrival_rate}, Service rate μ: {service_rate:.2f}, Utilization factor ρ: {rho}")
    print(f"Theoretical traversal time average: {theoretical_avg_traversal_time:.5f}\n")
    print(f"Naive estimator: {naive_est:.5f}, Variance: {naive_est_variance:.5f}")
    print(f"Control variate estimator: {cv_estimator:.5f}, Variance: {cv_estimator_variance:.5f}, Theoretical variance reduction factor: {cv_variance_reduction_factor}, Effective variance reduction factor: {(naive_est_variance / cv_estimator_variance)}")
    print(f"Post-stratification estimator: {ps_estimator:.5f}, Variance: {ps_estimator_variance:.5f}, Effective variance reduction factor: {(naive_est_variance / ps_estimator_variance):.5f}")
    print("-" * 100)