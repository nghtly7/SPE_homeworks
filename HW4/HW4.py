# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
from scipy import stats as st
import matplotlib.pyplot as plt

#np.random.seed(76) # Reproducibility, change for a different random realization

def discrete_event_simulator_MM1(arrival_rate, service_rate, simulation_time): 

    # State variables
    current_time = 0.0
    server_busy = False
    queue = []  # Array of arrival times of packets in queue, the number of pkts in queue -> len(queue)
    
    event_list = [] # List of next scheduled events, each event is an array [time, event_type]
    # event_type can be: "start, "arrival", "departure", "end"

    # Metric variables
    total_waiting_time = 0.0 # Total time spent by all packet in the server (sum of waiting time of all packets that gets served)
    number_packets_served = 0 # Total number of packets served
    server_busy_time = 0.0 # Time spend by the server serving packets
    queue_length_time = 0 # Incremental length of the queue over time (length = number of packets waiting in the queue)
    packets_in_system_count = [] # Packets in system over time
    packets_in_system_time = 0 # Incremental count of packets in the system over time
    packets_in_system_running_average = [] # Average packets in the system over time - FOR INITIALIZIATION BIAS ANALYSIS
    event_count = 0


    # Add the start and the end of simulation
    event_list.append([0, "start"])
    event_list.append([simulation_time, "end"])
    
    # Simulation
    while len(event_list) > 0:
       
        event_list.sort(key=lambda event: event[0]) # Sort the events based on their time, for maintaining the chronological order 
        
        current_event = event_list.pop(0) # Take the next event from the first of the list
        event_time = current_event[0]
        event_type = current_event[1]
        
        # Update statistics related to time BEFORE the system state
        time_difference = event_time - current_time

        queue_length_time += len(queue) * time_difference

        if server_busy == True:
            server_busy_time += time_difference
        
        packets_in_system = len(queue)
        if server_busy == True:
            packets_in_system += 1 # Packets in the system = those in queue + those currently in service (1 max for MM1 queue)
        packets_in_system_count.append([current_time, packets_in_system])
        
        packets_in_system_time += packets_in_system * time_difference

        if current_time > 0: 
            running_average = packets_in_system_time / current_time
            packets_in_system_running_average.append([current_time, running_average])

        # Update the system state
        current_time = event_time

        if event_type == "start":
            next_arrival_time = np.random.exponential(1 / arrival_rate)  # Schedule the first arrival after the start or else nothing happens
            event_list.append([current_time + next_arrival_time, "arrival"])
            
        elif event_type == "arrival":
            event_count += 1
            if server_busy == False:
                server_busy = True
                service_time = np.random.exponential(1 / service_rate)
                event_list.append([current_time + service_time, "departure"])
            else:
                queue.append(current_time)
            next_arrival_time = np.random.exponential(1 / arrival_rate)
            event_list.append([current_time + next_arrival_time, "arrival"])
            
            
        elif event_type == "departure":
            event_count += 1
            number_packets_served += 1
            if len(queue) == 0:
                server_busy = False
            else:
                packet_arrival_time = queue.pop(0)  # Take first from queue
                waiting_time = current_time - packet_arrival_time
                total_waiting_time =+ waiting_time # da aggiustare?
                
                # Schedule departure of this packet
                service_time = np.random.exponential(1.0 / service_rate)
                event_list.append([current_time + service_time, "departure"])
                
        elif event_type == "end":
            break
    
    # Compute metrics, current_time is always simulation_time
    average_packets_queue = queue_length_time / current_time

    if number_packets_served > 0:
        average_waiting_time = total_waiting_time / number_packets_served
    else:
        average_waiting_time = 0

    server_utilization = server_busy_time / current_time

    average_packets_in_system = packets_in_system_time / current_time 

    return number_packets_served, average_packets_queue, average_waiting_time, server_utilization, packets_in_system_count, average_packets_in_system, packets_in_system_running_average, event_count


def initialization_bias_analyzer(arrival_rate, service_rate, simulation_time):

    _, _, _, _, _, _, packets_in_system_running_average, _ = discrete_event_simulator_MM1(arrival_rate, service_rate, simulation_time)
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
    plt.show()

    return 0



# EX1 QUESTION1

utilization_factors = [0.2, 0.4, 0.5, 0.75, 0.9, 0.95, 0.99]
plot = []
print(f"\nAVERAGE NUMBER OF PACKETS IN THE SYSTEM - INDIPENDENT REPLICATIONS\n")
print("-" * 100)

for i in range(len(utilization_factors)):
    rho = utilization_factors[i]
    service_rate = 1.0 # The higher -> higher arrival rate (for same fixed rho) -> more arrivals for time unit -> more events for fixed sim time (heavier/longer simulation)
    arrival_rate = rho * service_rate
    simulation_time = 100000.0

    theoretical_avg_packets = rho / (1 - rho)

    #Indipendent replications
    n_replications = 20
    average_packets_in_system_list = []
    confidence = 0.95
    eta = st.t.ppf((1 + confidence) / 2, n_replications - 1)

    initialization_bias_analyzer(arrival_rate, service_rate, simulation_time)

    for _ in range(n_replications):
        np.random.seed(np.random.randint(1, 1000))
        number_packets_served, average_packets_queue, average_waiting_time, server_utilization, packets_in_system_count, average_packets_in_system, packets_in_system_running_average, event_count = discrete_event_simulator_MM1(arrival_rate, service_rate, simulation_time)
        average_packets_in_system_list.append(average_packets_in_system)

    ir_average_packets_in_system = np.mean(average_packets_in_system_list)
    ir_variance_packets_in_system = np.var(average_packets_in_system_list, ddof=1)
    confidence_semi_interval = eta * np.sqrt(ir_variance_packets_in_system / n_replications)

    plot.append(ir_variance_packets_in_system)

    print(f"Arrival rate λ: {arrival_rate}, Service rate μ: {service_rate}, Utilization factor ρ: {rho}")
    print(f"Theoretical average packets in system at convergence: {theoretical_avg_packets:.5f}")
    print(f"Average packets in the system obtained with simulation ({n_replications} replications): {ir_average_packets_in_system:.5f} ± {confidence_semi_interval:.5f} [confidence {confidence*100}%]")
    print(f"event count: {event_count}")
    print("-" * 100)


plt.figure(figsize=(10, 6))
plt.plot(utilization_factors, plot)
plt.xlabel('ρ')
plt.ylabel('Var(N) [dB]')
plt.yscale('log')
plt.grid(visible=True)
plt.show()


