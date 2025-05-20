# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as st

np.random.seed(76) # Reproducibility, change for a different random realization

# Exercise 1: M/M/1 Queue-Server System Simulator

class Event:
    """Class representing an event in the simulation."""
    def __init__(self, time, event_type):
        self.time = time
        self.event_type = event_type  # 'arrival', 'departure', 'start', 'end'
        self.next = None  # Link to the next event in time

class EventList:
    """Class representing an ordered list of events."""
    def __init__(self):
        self.head = None
        self.tail = None
    
    def insert(self, event):
        """Insert an event in order of increasing time."""
        if self.head is None:
            # Empty list
            self.head = event
            self.tail = event
            return
        
        if event.time < self.head.time:
            # Insert at the beginning
            event.next = self.head
            self.head = event
            return
        
        # Find the right position
        current = self.head
        while current.next is not None and current.next.time <= event.time:
            current = current.next
        
        # Insert after current
        event.next = current.next
        current.next = event
        
        # Update tail if needed
        if current == self.tail:
            self.tail = event
    
    def remove_head(self):
        """Remove and return the head of the list."""
        if self.head is None:
            return None
        
        event = self.head
        self.head = self.head.next
        
        if self.head is None:
            self.tail = None
        
        return event

class MM1Simulator:
    """Simulator for an M/M/1 queue-server system."""
    def __init__(self, arrival_rate, service_rate, simulation_time):
        self.arrival_rate = arrival_rate  # λ
        self.service_rate = service_rate  # μ
        self.simulation_time = simulation_time
        
        self.event_list = EventList()
        self.queue = []  # List of packets in queue
        self.server_busy = False
        
        self.current_time = 0
        self.num_packets_in_system = 0
        
        # Statistics
        self.packets_in_system_time = []  # List of (time, num_packets) tuples
        self.packet_sojourn_times = []  # Time spent by each packet in the system
        self.arrival_times = {}  # Dictionary mapping packet ID to arrival time
        self.next_packet_id = 0
        
        # Initialize the simulation
        self._initialize()
    
    def _initialize(self):
        """Initialize the simulation with start and first arrival events."""
        # Add start event
        start_event = Event(0, 'start')
        self.event_list.insert(start_event)
        
        # Add end event
        end_event = Event(self.simulation_time, 'end')
        self.event_list.insert(end_event)
        
        # Schedule first arrival
        first_arrival_time = np.random.exponential(1/self.arrival_rate)
        first_arrival = Event(first_arrival_time, 'arrival')
        self.event_list.insert(first_arrival)
    
    def _generate_next_arrival(self):
        """Generate the next arrival event."""
        next_arrival_time = self.current_time + np.random.exponential(1/self.arrival_rate)
        next_arrival = Event(next_arrival_time, 'arrival')
        self.event_list.insert(next_arrival)
    
    def _generate_departure(self):
        """Generate a departure event."""
        departure_time = self.current_time + np.random.exponential(1/self.service_rate)
        departure = Event(departure_time, 'departure')
        self.event_list.insert(departure)
    
    def _handle_arrival(self):
        """Handle an arrival event."""
        # Generate next arrival
        self._generate_next_arrival()
        
        # Assign packet ID and record arrival time
        packet_id = self.next_packet_id
        self.next_packet_id += 1
        self.arrival_times[packet_id] = self.current_time
        
        # Update number of packets in system
        self.num_packets_in_system += 1
        self.packets_in_system_time.append((self.current_time, self.num_packets_in_system))
        
        if not self.server_busy:
            # Server is free, seize it
            self.server_busy = True
            self._generate_departure()
        else:
            # Server is busy, add to queue
            self.queue.append(packet_id)
    
    def _handle_departure(self):
        """Handle a departure event."""
        # Record packet sojourn time
        departing_packet_id = self.next_packet_id - self.num_packets_in_system
        sojourn_time = self.current_time - self.arrival_times[departing_packet_id]
        self.packet_sojourn_times.append(sojourn_time)
        
        # Update number of packets in system
        self.num_packets_in_system -= 1
        self.packets_in_system_time.append((self.current_time, self.num_packets_in_system))
        
        if self.queue:
            # Queue is not empty, process next packet
            self.queue.pop(0)  # Remove first packet from queue
            self._generate_departure()
        else:
            # Queue is empty, release server
            self.server_busy = False
    
    def run(self):
        """Run the simulation."""
        while True:
            event = self.event_list.remove_head()
            if event is None:
                break
            
            self.current_time = event.time
            
            if event.event_type == 'start':
                # Start of simulation, nothing to do
                pass
            elif event.event_type == 'end':
                # End of simulation
                break
            elif event.event_type == 'arrival':
                self._handle_arrival()
            elif event.event_type == 'departure':
                self._handle_departure()
    
    def get_average_packets(self):
        """Calculate the average number of packets in the system."""
        if not self.packets_in_system_time:
            return 0
        
        total_time = 0
        total_packets_time = 0
        
        for i in range(1, len(self.packets_in_system_time)):
            time_diff = self.packets_in_system_time[i][0] - self.packets_in_system_time[i-1][0]
            total_time += time_diff
            total_packets_time += time_diff * self.packets_in_system_time[i-1][1]
        
        return total_packets_time / total_time if total_time > 0 else 0
    
    def get_theoretical_average_packets(self):
        """Calculate the theoretical average number of packets in the system."""
        rho = self.arrival_rate / self.service_rate
        return rho / (1 - rho) if rho < 1 else float('inf')
    
    def get_average_sojourn_time(self):
        """Calculate the average time a packet spends in the system."""
        return np.mean(self.packet_sojourn_times) if self.packet_sojourn_times else 0
    
    def get_theoretical_sojourn_time(self):
        """Calculate the theoretical average sojourn time."""
        return 1 / (self.service_rate - self.arrival_rate) if self.arrival_rate < self.service_rate else float('inf')
    
    def plot_packets_in_system(self):
        """Plot the number of packets in the system over time."""
        times, packets = zip(*self.packets_in_system_time)
        
        plt.figure(figsize=(10, 6))
        plt.step(times, packets, where='post')
        plt.axhline(y=self.get_average_packets(), color='r', linestyle='-', label=f'Simulated Avg: {self.get_average_packets():.4f}')
        plt.axhline(y=self.get_theoretical_average_packets(), color='g', linestyle='--', 
                   label=f'Theoretical Avg: {self.get_theoretical_average_packets():.4f}')
        plt.xlabel('Time')
        plt.ylabel('Number of Packets in System')
        plt.title(f'M/M/1 Queue (λ={self.arrival_rate}, μ={self.service_rate}, ρ={self.arrival_rate/self.service_rate:.2f})')
        plt.legend()
        plt.grid(True)
        return plt

# Exercise 2: Variance Reduction Techniques

class MM1SimulatorWithVR(MM1Simulator):
    """Extended MM1Simulator with variance reduction techniques."""
    
    def __init__(self, arrival_rate, service_rate, simulation_time):
        super().__init__(arrival_rate, service_rate, simulation_time)
        self.strata_sojourn_times = {}  # Dictionary mapping strata to list of sojourn times
    
    def _handle_arrival(self):
        """Handle an arrival event with stratification."""
        # Generate next arrival
        self._generate_next_arrival()
        
        # Assign packet ID and record arrival time
        packet_id = self.next_packet_id
        self.next_packet_id += 1
        self.arrival_times[packet_id] = self.current_time
        
        # Update number of packets in system
        self.num_packets_in_system += 1
        self.packets_in_system_time.append((self.current_time, self.num_packets_in_system))
        
        # Record the stratum (number of packets in system when this packet arrives)
        stratum = self.num_packets_in_system - 1  # -1 because we already incremented
        
        if not self.server_busy:
            # Server is free, seize it
            self.server_busy = True
            self._generate_departure()
        else:
            # Server is busy, add to queue
            self.queue.append((packet_id, stratum))
    
    def _handle_departure(self):
        """Handle a departure event with stratification."""
        # Record packet sojourn time
        departing_packet_id = self.next_packet_id - self.num_packets_in_system
        sojourn_time = self.current_time - self.arrival_times[departing_packet_id]
        self.packet_sojourn_times.append(sojourn_time)
        
        # Record sojourn time by stratum
        if len(self.queue) > 0:
            # The departing packet's stratum is the one at the head of the queue
            stratum = self.queue[0][1] if isinstance(self.queue[0], tuple) else 0
        else:
            stratum = 0
            
        if stratum not in self.strata_sojourn_times:
            self.strata_sojourn_times[stratum] = []
        self.strata_sojourn_times[stratum].append(sojourn_time)
        
        # Update number of packets in system
        self.num_packets_in_system -= 1
        self.packets_in_system_time.append((self.current_time, self.num_packets_in_system))
        
        if self.queue:
            # Queue is not empty, process next packet
            self.queue.pop(0)  # Remove first packet from queue
            self._generate_departure()
        else:
            # Queue is empty, release server
            self.server_busy = False
    
    def get_stratified_sojourn_time(self):
        """Calculate the stratified estimate of the average sojourn time."""
        if not self.strata_sojourn_times:
            return 0
        
        # Calculate the probability of each stratum
        total_arrivals = sum(len(times) for times in self.strata_sojourn_times.values())
        stratum_probs = {stratum: len(times) / total_arrivals 
                         for stratum, times in self.strata_sojourn_times.items()}
        
        # Calculate the stratified estimate
        stratified_estimate = sum(np.mean(times) * stratum_probs[stratum] 
                                 for stratum, times in self.strata_sojourn_times.items())
        
        return stratified_estimate
    
    def get_variance_reduction(self):
        """Calculate the variance reduction achieved by stratification."""
        if not self.packet_sojourn_times or not self.strata_sojourn_times:
            return 0
        
        # Variance of the naive estimator
        naive_variance = np.var(self.packet_sojourn_times) / len(self.packet_sojourn_times)
        
        # Variance of the stratified estimator
        total_arrivals = sum(len(times) for times in self.strata_sojourn_times.values())
        stratum_probs = {stratum: len(times) / total_arrivals 
                         for stratum, times in self.strata_sojourn_times.items()}
        
        stratified_variance = sum((np.var(times) / len(times)) * (stratum_probs[stratum]**2)
                                 for stratum, times in self.strata_sojourn_times.items())
        
        # Variance reduction
        variance_reduction = 1 - (stratified_variance / naive_variance) if naive_variance > 0 else 0
        
        return variance_reduction

# Main execution for Exercise 1
def run_exercise1():
    print("Exercise 1: M/M/1 Queue-Server System Simulator")
    
    # Parameters
    arrival_rate = 1.0  # λ
    service_rate = 2.0  # μ
    simulation_time = 1000.0
    
    # Run simulation
    simulator = MM1Simulator(arrival_rate, service_rate, simulation_time)
    simulator.run()
    
    # Results
    avg_packets = simulator.get_average_packets()
    theoretical_avg = simulator.get_theoretical_average_packets()
    
    print(f"Average number of packets in system: {avg_packets:.4f}")
    print(f"Theoretical average (ρ/(1-ρ)): {theoretical_avg:.4f}")
    print(f"Difference: {abs(avg_packets - theoretical_avg):.4f}")
    
    # Plot
    plt = simulator.plot_packets_in_system()
    plt.savefig('mm1_packets_in_system.png')
    plt.close()
    
    # Experiment with different λ and μ values
    print("\nExperimenting with different λ and μ values:")
    
    rho_values = [0.1, 0.5, 0.8, 0.9, 0.95]
    results = []
    
    for rho in rho_values:
        # Keep μ=2.0 and adjust λ to get desired ρ
        lambda_val = rho * service_rate
        
        simulator = MM1Simulator(lambda_val, service_rate, simulation_time)
        simulator.run()
        
        avg_packets = simulator.get_average_packets()
        theoretical_avg = simulator.get_theoretical_average_packets()
        
        results.append((rho, lambda_val, service_rate, avg_packets, theoretical_avg))
    
    # Print results
    print("\nρ\tλ\tμ\tSimulated Avg\tTheoretical Avg\tDifference")
    for rho, lambda_val, mu_val, avg, theo_avg in results:
        print(f"{rho:.2f}\t{lambda_val:.2f}\t{mu_val:.2f}\t{avg:.4f}\t\t{theo_avg:.4f}\t\t{abs(avg - theo_avg):.4f}")
    
    # Plot convergence
    plt.figure(figsize=(10, 6))
    plt.plot(rho_values, [r[3] for r in results], 'o-', label='Simulated')
    plt.plot(rho_values, [r[4] for r in results], 's--', label='Theoretical')
    plt.xlabel('Traffic Intensity (ρ)')
    plt.ylabel('Average Number of Packets')
    plt.title('Convergence to Theoretical Value')
    plt.legend()
    plt.grid(True)
    plt.savefig('mm1_convergence.png')
    plt.close()

# Main execution for Exercise 2
def run_exercise2():
    print("\nExercise 2: Variance Reduction Techniques")
    
    # Parameters
    arrival_rate = 1.0  # λ
    service_rate = 2.0  # μ
    simulation_time = 1000.0
    
    # Run simulation with variance reduction
    simulator = MM1SimulatorWithVR(arrival_rate, service_rate, simulation_time)
    simulator.run()
    
    # Results
    naive_sojourn_time = simulator.get_average_sojourn_time()
    stratified_sojourn_time = simulator.get_stratified_sojourn_time()
    theoretical_sojourn_time = simulator.get_theoretical_sojourn_time()
    variance_reduction = simulator.get_variance_reduction()
    
    print(f"Naive estimator (sample mean): {naive_sojourn_time:.4f}")
    print(f"Stratified estimator: {stratified_sojourn_time:.4f}")
    print(f"Theoretical sojourn time (1/(μ-λ)): {theoretical_sojourn_time:.4f}")
    print(f"Variance reduction: {variance_reduction:.2%}")
    
    # Calculate confidence intervals
    alpha = 0.05  # 95% confidence
    
    # For naive estimator
    n_naive = len(simulator.packet_sojourn_times)
    std_naive = np.std(simulator.packet_sojourn_times, ddof=1)
    margin_naive = st.t.ppf(1 - alpha/2, n_naive - 1) * std_naive / np.sqrt(n_naive)
    
    # For stratified estimator
    # This is a simplified approach - a more rigorous approach would involve calculating
    # the variance of the stratified estimator directly
    total_arrivals = sum(len(times) for times in simulator.strata_sojourn_times.values())
    stratum_probs = {stratum: len(times) / total_arrivals 
                     for stratum, times in simulator.strata_sojourn_times.items()}
    
    stratified_variance = sum((np.var(times, ddof=1) / len(times)) * (stratum_probs[stratum]**2)
                             for stratum, times in simulator.strata_sojourn_times.items())
    
    margin_stratified = st.t.ppf(1 - alpha/2, total_arrivals - 1) * np.sqrt(stratified_variance)
    
    print("\nConfidence Intervals (95%):")
    print(f"Naive: {naive_sojourn_time:.4f} ± {margin_naive:.4f}")
    print(f"Stratified: {stratified_sojourn_time:.4f} ± {margin_stratified:.4f}")
    
    # Plot histogram of sojourn times by stratum
    plt.figure(figsize=(12, 8))
    
    max_stratum = max(simulator.strata_sojourn_times.keys())
    num_strata = min(5, max_stratum + 1)  # Show at most 5 strata
    
    for i in range(num_strata):
        if i in simulator.strata_sojourn_times:
            plt.hist(simulator.strata_sojourn_times[i], alpha=0.5, bins=20, 
                    label=f'Stratum {i} (n={len(simulator.strata_sojourn_times[i])})')
    
    plt.axvline(x=naive_sojourn_time, color='r', linestyle='-', 
               label=f'Naive Estimate: {naive_sojourn_time:.4f}')
    plt.axvline(x=stratified_sojourn_time, color='g', linestyle='--', 
               label=f'Stratified Estimate: {stratified_sojourn_time:.4f}')
    plt.axvline(x=theoretical_sojourn_time, color='k', linestyle=':', 
               label=f'Theoretical: {theoretical_sojourn_time:.4f}')
    
    plt.xlabel('Sojourn Time')
    plt.ylabel('Frequency')
    plt.title('Distribution of Sojourn Times by Stratum')
    plt.legend()
    plt.grid(True)
    plt.savefig('mm1_sojourn_times_by_stratum.png')
    plt.close()

if __name__ == "__main__":
    run_exercise1()
    run_exercise2()