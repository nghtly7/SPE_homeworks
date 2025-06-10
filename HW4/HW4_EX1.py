# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
from scipy import stats as st
import matplotlib.pyplot as plt


def discrete_event_simulator_MM1(arrival_rate, service_rate, simulation_time, truncation_time):
    
    # State variables
    current_time = 0.0
    server_busy = False
    queue = []  # Array of arrival times of packets in queue, the number of pkts in queue -> len(queue)
    
    event_list = [] # List of next scheduled events, each event is an array [time, event_type]
    # event_type can be: "start, "arrival", "departure", "end"
    
    # Metrics for traversal time analysis (after truncation)
    traversal_times = []  # List of traversal times for packets that depart after truncation
    queue_lengths_at_arrival = []  # Queue length when each packet (that departs after truncation) arrived
    packets_info = []  # [arrival_time, queue_length_at_arrival] for packets in system
    
    packets_in_system_time_all = 0 # Incremental count of packets in the system over time from beginning
    
    # Variables related to the analysis of the initialization bias
    packets_in_system_count = [] # Packets in system over time
    packets_in_system_running_average = [] # Average packets in the system over time - FOR INITIALIZATION BIAS ANALYSIS
    event_count = 0

    # Metrics computed after truncation time (for bias removal)
    total_waiting_time = 0.0  # Total time spent by all packet in the server after truncation time (sum of waiting time of all packets that gets served)
    packets_in_system_time = 0 # Incremental count of packets in the system over time after truncation time

    # Truncation time state variables
    truncation_time_reached = False
    server_busy_time_at_truncation = 0.0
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
            
            if server_busy:
                server_busy_time_at_truncation += time_to_truncation
                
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
        packets_in_system_time = packets_in_system_time_all - packets_in_system_time_at_truncation
        average_packets_in_system = packets_in_system_time / effective_time
    else:
        average_packets_in_system = 0


    return (packets_in_system_count, average_packets_in_system, 
            packets_in_system_running_average, event_count, traversal_times, queue_lengths_at_arrival)


def initialization_bias_analyzer_avg_packets(arrival_rate, service_rate, simulation_time):

    _, _, packets_in_system_running_average, _, _, _ = discrete_event_simulator_MM1(arrival_rate, service_rate, simulation_time, 0)
    time = np.array(packets_in_system_running_average)[:, 0]
    moving_average = np.array(packets_in_system_running_average)[:, 1]

    rho = arrival_rate / service_rate
    theoretical_avg_packets = rho / (1 - rho)

    plt.figure(figsize=(10, 6))
    plt.plot(time, moving_average)
    plt.axhline(y=theoretical_avg_packets, color='red', linestyle='--', label='Theoretical average at convergence')
    plt.xlabel('t')
    plt.ylabel('Instantaneous average number of packets in the system')
    plt.grid(visible=True)
    plt.title(f"Initialization bias analysis ρ = {rho}")
    plt.legend()
    plt.show(block=False)

    return 0


if __name__ == "__main__": # So it doesnt execute when imported in HW4_EX2
    utilization_factors = [0.2, 0.4, 0.5, 0.75, 0.9, 0.95, 0.99]
    truncation_times = [100, 250, 500, 2000, 2000, 20000 ,20000]
    plot_var_N = []
    print(f"\nAVERAGE NUMBER OF PACKETS IN THE SYSTEM - INDIPENDENT REPLICATIONS\n")
    print("-" * 100)

    for i in range(len(utilization_factors)):
        rho = utilization_factors[i]
        arrival_rate = 10.0
        service_rate = arrival_rate / rho
        theoretical_avg_packets = rho / (1 - rho)

        simulation_time = 10000.0
        if rho > 0.9:
            simulation_time *= 10

        truncation_time = truncation_times[i]

        # Indipendent replications
        n_replications = 30
        average_packets_in_system_list = []
        confidence = 0.95
        eta = st.t.ppf((1 + confidence) / 2, n_replications - 1)

        initialization_bias_analyzer_avg_packets(arrival_rate, service_rate, simulation_time)

        for i in range(n_replications):
            np.random.seed(np.random.randint(1, 1000))
            _, average_packets_in_system,packets_in_system_running_average, event_count, _, _ = discrete_event_simulator_MM1(arrival_rate, service_rate, simulation_time, truncation_time)
            average_packets_in_system_list.append(average_packets_in_system)


        ir_average_packets_in_system = np.mean(average_packets_in_system_list)
        ir_variance_estimator = np.var(average_packets_in_system_list, ddof=1)
        confidence_semi_interval = eta * np.sqrt(ir_variance_estimator / n_replications)

        plot_var_N.append(ir_variance_estimator)

        print(f"Arrival rate λ: {arrival_rate}, Service rate μ: {service_rate:.2f}, Utilization factor ρ: {rho}")
        print(f"Theoretical average packets in system at convergence: {theoretical_avg_packets:.5f}")
        print(f"Average packets in the system obtained with simulation ({n_replications} replications): {ir_average_packets_in_system:.5f} ± {confidence_semi_interval:.5f} [confidence {confidence*100}%]")
        print(f"event count: {event_count}")
        print("-" * 100)

    plt.figure(figsize=(10, 6))
    plt.plot(utilization_factors, plot_var_N)
    plt.xlabel('ρ')
    plt.ylabel('Var(N) [dB]')
    plt.yscale('log')
    plt.grid(visible=True)
    plt.show(block=False)


    # Hold on all the figures opened, each in a different window
    plt.show()