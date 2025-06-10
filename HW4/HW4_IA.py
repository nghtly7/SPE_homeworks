# Davide Martini [257016]
# Giulio Spaliviero [258789]
# Exercise 2: Estimating Average Packet Traversal Time with Variance Reduction

import numpy as np
from scipy import stats as st
import matplotlib.pyplot as plt


def discrete_event_simulator_MM1_with_traversal(arrival_rate, service_rate, simulation_time, truncation_time):
    
    # State variables
    current_time = 0.0
    server_busy = False
    queue = []  # Array of arrival times of packets in queue
    
    event_list = [] # List of next scheduled events
    
    # Metrics for traversal time analysis (after truncation)
    traversal_times = []  # List of traversal times for packets that depart after truncation
    queue_lengths_at_arrival = []  # Queue length when each packet (that departs after truncation) arrived
    packets_info = []  # Store [arrival_time, queue_length_at_arrival] for packets in system
    
    # Original metrics
    server_busy_time_all = 0.0
    queue_length_time_all = 0
    packets_in_system_time_all = 0
    
    total_waiting_time = 0.0
    number_packets_served = 0
    server_busy_time = 0.0
    queue_length_time = 0
    packets_in_system_time = 0
    
    packets_in_system_count = []
    packets_in_system_running_average = []
    event_count = 0
    
    truncation_time_reached = False
    server_busy_time_at_truncation = 0.0
    queue_length_time_at_truncation = 0.0
    packets_in_system_time_at_truncation = 0.0

    # Add start and end events
    event_list.append([0, "start"])
    event_list.append([simulation_time, "end"])
    
    # Simulation loop
    while len(event_list) > 0:
        event_list.sort(key=lambda event: event[0])
        
        current_event = event_list.pop(0)
        event_time = current_event[0]
        event_type = current_event[1]
        
        # Update statistics
        time_difference = event_time - current_time
        queue_length_time_all += len(queue) * time_difference

        if server_busy:
            server_busy_time_all += time_difference
        
        packets_in_system = len(queue) + (1 if server_busy else 0)
        packets_in_system_count.append([current_time, packets_in_system])
        packets_in_system_time_all += packets_in_system * time_difference

        if current_time > 0:
            running_average = packets_in_system_time_all / current_time
            packets_in_system_running_average.append([current_time, running_average])

        # Truncation time check
        if not truncation_time_reached and event_time >= truncation_time:
            truncation_time_reached = True
            time_to_truncation = truncation_time - current_time
            
            server_busy_time_at_truncation = server_busy_time_all
            if server_busy:
                server_busy_time_at_truncation += time_to_truncation
                
            queue_length_time_at_truncation = queue_length_time_all + len(queue) * time_to_truncation
            packets_in_system_time_at_truncation = packets_in_system_time_all + packets_in_system * time_to_truncation

        current_time = event_time

        if event_type == "start":
            next_arrival_time = np.random.exponential(1 / arrival_rate)
            event_list.append([current_time + next_arrival_time, "arrival"])
            
        elif event_type == "arrival":
            event_count += 1
            current_queue_length = len(queue)
            
            if not server_busy:
                server_busy = True
                service_time = np.random.exponential(1 / service_rate)
                event_list.append([current_time + service_time, "departure"])
                # Store packet info for the packet that goes directly to service
                packets_info.append([current_time, current_queue_length])
            else:
                queue.append(current_time)
                # Store packet info for the packet that goes to queue
                packets_info.append([current_time, current_queue_length])
            
            next_arrival_time = np.random.exponential(1 / arrival_rate)
            event_list.append([current_time + next_arrival_time, "arrival"])
            
        elif event_type == "departure":
            event_count += 1
            
            # Find the packet info for the departing packet
            if packets_info:
                packet_arrival_time, queue_length_at_arrival = packets_info.pop(0)
                traversal_time = current_time - packet_arrival_time
                
                # Only record data for packets that depart after truncation time
                if current_time >= truncation_time:
                    traversal_times.append(traversal_time)
                    queue_lengths_at_arrival.append(queue_length_at_arrival)
                    number_packets_served += 1
            
            if len(queue) == 0:
                server_busy = False
            else:
                packet_arrival_time = queue.pop(0)
                waiting_time = current_time - packet_arrival_time
                
                if current_time >= truncation_time:
                    total_waiting_time += waiting_time
                
                service_time = np.random.exponential(1.0 / service_rate)
                event_list.append([current_time + service_time, "departure"])
                
        elif event_type == "end":
            break
    
    # Compute final metrics
    effective_time = current_time - truncation_time
    
    if effective_time > 0:
        server_busy_time = server_busy_time_all - server_busy_time_at_truncation
        queue_length_time = queue_length_time_all - queue_length_time_at_truncation
        packets_in_system_time = packets_in_system_time_all - packets_in_system_time_at_truncation
        
        average_packets_queue = queue_length_time / effective_time
        server_utilization = server_busy_time / effective_time
        average_packets_in_system = packets_in_system_time / effective_time
    else:
        average_packets_queue = 0
        server_utilization = 0
        average_packets_in_system = 0

    if number_packets_served > 0:
        average_waiting_time = total_waiting_time / number_packets_served
    else:
        average_waiting_time = 0

    return (number_packets_served, average_packets_queue, average_waiting_time, 
            server_utilization, packets_in_system_count, average_packets_in_system, 
            packets_in_system_running_average, event_count, traversal_times, queue_lengths_at_arrival)


def naive_estimator(traversal_times):
    """
    Naive estimator: simple sample mean of traversal times
    """
    if len(traversal_times) == 0:
        return 0, 0
    
    mean_traversal = np.mean(traversal_times)
    variance_traversal = np.var(traversal_times, ddof=1)
    
    return mean_traversal, variance_traversal


def control_variate_estimator(traversal_times, queue_lengths_at_arrival, rho):
    """
    Control variate using number of packets in queue as control variable
    The control variable is the queue length when each packet arrives
    """
    if len(traversal_times) == 0 or len(queue_lengths_at_arrival) == 0:
        return 0, 0, 0
    
    X = np.array(traversal_times)  # Primary variable (traversal times)
    Y = np.array(queue_lengths_at_arrival)  # Control variable (queue lengths at arrival)
    
    # Theoretical expected value of control variable
    # E[queue length] = rho^2 / (1 - rho) for MM1 queue
    mu_Y = (rho**2) / (1 - rho)
    
    # Sample means
    X_bar = np.mean(X)
    Y_bar = np.mean(Y)
    
    # Covariance and variance calculations
    cov_XY = np.cov(X, Y)[0, 1]
    var_Y = np.var(Y, ddof=1)
    var_X = np.var(X, ddof=1)
    
    # Optimal control coefficient
    if var_Y > 0:
        c_optimal = cov_XY / var_Y
    else:
        c_optimal = 0
    
    # Control variate estimator
    X_cv = X_bar - c_optimal * (Y_bar - mu_Y)
    
    # Variance of control variate estimator
    if var_Y > 0:
        var_X_cv = var_X * (1 - (cov_XY**2) / (var_X * var_Y))
    else:
        var_X_cv = var_X
    
    # Variance reduction factor
    variance_reduction = var_X / var_X_cv if var_X_cv > 0 else 1
    
    return X_cv, var_X_cv, variance_reduction


def post_stratification_estimator(traversal_times, queue_lengths_at_arrival, rho, max_stratum=10):
    """
    Post-stratification where strata are defined by queue length at arrival
    """
    if len(traversal_times) == 0 or len(queue_lengths_at_arrival) == 0:
        return 0, 0, 0
    
    X = np.array(traversal_times)
    strata = np.array(queue_lengths_at_arrival)
    
    # Limit strata to avoid empty strata
    strata = np.minimum(strata, max_stratum)
    
    # Theoretical probabilities for each stratum (geometric distribution)
    # P(queue length = k) = rho^k * (1 - rho) for k = 0, 1, 2, ...
    theoretical_probs = {}
    for k in range(max_stratum + 1):
        if k < max_stratum:
            theoretical_probs[k] = (rho**k) * (1 - rho)
        else:
            # Probability for stratum max_stratum and above
            theoretical_probs[k] = rho**max_stratum
    
    # Normalize theoretical probabilities
    total_prob = sum(theoretical_probs.values())
    for k in theoretical_probs:
        theoretical_probs[k] /= total_prob
    
    # Calculate sample means and counts for each stratum
    stratum_means = {}
    stratum_counts = {}
    stratum_vars = {}
    
    unique_strata = np.unique(strata)
    total_samples = len(X)
    
    for k in unique_strata:
        mask = (strata == k)
        stratum_samples = X[mask]
        stratum_counts[k] = len(stratum_samples)
        stratum_means[k] = np.mean(stratum_samples)
        stratum_vars[k] = np.var(stratum_samples, ddof=1) if len(stratum_samples) > 1 else 0
    
    # Post-stratified estimator
    ps_estimate = 0
    ps_variance = 0
    
    for k in unique_strata:
        if k in theoretical_probs and stratum_counts[k] > 0:
            weight = theoretical_probs[k]
            ps_estimate += weight * stratum_means[k]
            # Variance contribution from this stratum
            ps_variance += (weight**2) * stratum_vars[k] / stratum_counts[k]
    
    # Calculate naive variance for comparison
    naive_variance = np.var(X, ddof=1)
    
    # Variance reduction factor
    variance_reduction = naive_variance / ps_variance if ps_variance > 0 else 1
    
    return ps_estimate, ps_variance, variance_reduction


def run_traversal_time_analysis():
    """
    Main function to run the traversal time analysis with variance reduction techniques
    """
    
    print("EXERCISE 2: AVERAGE PACKET TRAVERSAL TIME ESTIMATION")
    print("=" * 80)
    
    # Test parameters
    utilization_factors = [0.2, 0.4, 0.5, 0.75, 0.9, 0.95]
    n_replications = 30
    confidence = 0.95
    eta = st.t.ppf((1 + confidence) / 2, n_replications - 1)
    
    results = []
    
    for rho in utilization_factors:
        print(f"\nUtilization factor ρ = {rho}")
        print("-" * 50)
        
        arrival_rate = 10
        service_rate = arrival_rate / rho
        theoretical_traversal_time = 1 / (service_rate - arrival_rate)
        
        # Adjust simulation parameters based on utilization
        simulation_time = 10000.0
        truncation_time = 500
        if rho > 0.9:
            simulation_time *= 5
            truncation_time *= 4
        elif rho > 0.75:
            simulation_time *= 2
            truncation_time *= 2
        
        # Storage for replication results
        naive_estimates = []
        naive_variances = []
        cv_estimates = []
        cv_variances = []
        cv_reductions = []
        ps_estimates = []
        ps_variances = []
        ps_reductions = []
        
        # Run replications
        for rep in range(n_replications):
            np.random.seed(np.random.randint(1, 10000))
            
            # Run simulation
            result = discrete_event_simulator_MM1_with_traversal(
                arrival_rate, service_rate, simulation_time, truncation_time
            )
            
            traversal_times = result[8]
            queue_lengths_at_arrival = result[9]
            
            if len(traversal_times) > 0:
                # Naive estimator
                naive_mean, naive_var = naive_estimator(traversal_times)
                naive_estimates.append(naive_mean)
                naive_variances.append(naive_var)
                
                # Control variate estimator
                cv_mean, cv_var, cv_reduction = control_variate_estimator(
                    traversal_times, queue_lengths_at_arrival, rho
                )
                cv_estimates.append(cv_mean)
                cv_variances.append(cv_var)
                cv_reductions.append(cv_reduction)
                
                # Post-stratification estimator
                ps_mean, ps_var, ps_reduction = post_stratification_estimator(
                    traversal_times, queue_lengths_at_arrival, rho
                )
                ps_estimates.append(ps_mean)
                ps_variances.append(ps_var)
                ps_reductions.append(ps_reduction)
        
        # Calculate confidence intervals
        if len(naive_estimates) > 0:
            # Naive estimator results
            naive_mean_est = np.mean(naive_estimates)
            naive_mean_var = np.var(naive_estimates, ddof=1)
            naive_ci = eta * np.sqrt(naive_mean_var / n_replications)
            avg_naive_var = np.mean(naive_variances)
            
            # Control variate results
            cv_mean_est = np.mean(cv_estimates)
            cv_mean_var = np.var(cv_estimates, ddof=1)
            cv_ci = eta * np.sqrt(cv_mean_var / n_replications)
            avg_cv_var = np.mean(cv_variances)
            avg_cv_reduction = np.mean(cv_reductions)
            
            # Post-stratification results
            ps_mean_est = np.mean(ps_estimates)
            ps_mean_var = np.var(ps_estimates, ddof=1)
            ps_ci = eta * np.sqrt(ps_mean_var / n_replications)
            avg_ps_var = np.mean(ps_variances)
            avg_ps_reduction = np.mean(ps_reductions)
            
            # Store results
            results.append({
                'rho': rho,
                'theoretical': theoretical_traversal_time,
                'naive_mean': naive_mean_est,
                'naive_ci': naive_ci,
                'naive_var': avg_naive_var,
                'cv_mean': cv_mean_est,
                'cv_ci': cv_ci,
                'cv_var': avg_cv_var,
                'cv_reduction': avg_cv_reduction,
                'ps_mean': ps_mean_est,
                'ps_ci': ps_ci,
                'ps_var': avg_ps_var,
                'ps_reduction': avg_ps_reduction
            })
            
            # Print results
            print(f"Theoretical traversal time: {theoretical_traversal_time:.6f}")
            print(f"Naive estimator: {naive_mean_est:.6f} ± {naive_ci:.6f}")
            print(f"Control variate: {cv_mean_est:.6f} ± {cv_ci:.6f} (VR: {avg_cv_reduction:.2f})")
            print(f"Post-stratification: {ps_mean_est:.6f} ± {ps_ci:.6f} (VR: {avg_ps_reduction:.2f})")
            print(f"Variance reduction factors - CV: {avg_cv_reduction:.2f}, PS: {avg_ps_reduction:.2f}")
    
    # Plot results
    if results:
        plot_results(results)
    
    return results


def plot_results(results):
    """
    Plot comparison of estimators and variance reduction factors
    """
    rhos = [r['rho'] for r in results]
    theoretical = [r['theoretical'] for r in results]
    naive_means = [r['naive_mean'] for r in results]
    cv_means = [r['cv_mean'] for r in results]
    ps_means = [r['ps_mean'] for r in results]
    cv_reductions = [r['cv_reduction'] for r in results]
    ps_reductions = [r['ps_reduction'] for r in results]
    
    # Plot 1: Comparison of estimators
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(rhos, theoretical, 'k-', label='Theoretical', linewidth=2)
    plt.plot(rhos, naive_means, 'b--o', label='Naive estimator')
    plt.plot(rhos, cv_means, 'r--s', label='Control variate')
    plt.plot(rhos, ps_means, 'g--^', label='Post-stratification')
    plt.xlabel('Utilization factor ρ')
    plt.ylabel('Average traversal time')
    plt.title('Comparison of Estimators')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Variance reduction factors
    plt.subplot(1, 2, 2)
    plt.plot(rhos, cv_reductions, 'r-o', label='Control variate')
    plt.plot(rhos, ps_reductions, 'g-s', label='Post-stratification')
    plt.axhline(y=1, color='k', linestyle='--', alpha=0.5, label='No reduction')
    plt.xlabel('Utilization factor ρ')
    plt.ylabel('Variance reduction factor')
    plt.title('Variance Reduction Performance')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    plt.tight_layout()
    plt.show(block=False)
    
    # Plot 3: Variance comparison
    plt.figure(figsize=(10, 6))
    naive_vars = [r['naive_var'] for r in results]
    cv_vars = [r['cv_var'] for r in results]
    ps_vars = [r['ps_var'] for r in results]
    
    plt.plot(rhos, naive_vars, 'b-o', label='Naive estimator')
    plt.plot(rhos, cv_vars, 'r-s', label='Control variate')
    plt.plot(rhos, ps_vars, 'g-^', label='Post-stratification')
    plt.xlabel('Utilization factor ρ')
    plt.ylabel('Variance of traversal time estimate')
    plt.title('Variance Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.show(block=False)


if __name__ == "__main__":
    # Run the analysis
    results = run_traversal_time_analysis()
    
    # Keep plots open
    plt.show()