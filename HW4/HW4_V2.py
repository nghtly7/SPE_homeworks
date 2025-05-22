# Davide Martini [257016]
# Giulio Spaliviero [258789]

import random

# Parameters
arrival_rate = 1.0  # λ
service_rate = 2.0  # μ (must be > λ)
packets_to_serve = 1000
warm_up_packets = 100  # discard first 100 packets from stats to remove transient effects

# Event types
START, ARRIVAL, DEPARTURE = "START", "ARRIVAL", "DEPARTURE"


# Event node class for linked list
class EventNode:
    def __init__(self, time, event_type):
        self.time = time
        self.event_type = event_type
        self.next = None


# Insert event into event list in chronological order
def insert_event_ordered(head, new_event):
    if head is None or new_event.time < head.time:
        new_event.next = head
        return new_event
    current = head
    while current.next is not None and current.next.time < new_event.time:
        current = current.next
    new_event.next = current.next
    current.next = new_event
    return head


# Simulation variables
event_list = None
server_busy = False
queue = []

packets_served = 0
packets_arrived = 0

total_waiting_time = 0.0  # waiting time in queue (excluding service)
total_time_in_system = 0.0  # waiting + service
area_under_qt = 0.0  # integral of queue length over time
last_event_time = 0.0

# Schedule first arrival event and start simulation
current_time = 0.0
event_list = insert_event_ordered(event_list, EventNode(current_time, START))

while packets_served < packets_to_serve:
    # Get next event
    current_event = event_list
    event_list = event_list.next
    prev_time = current_time
    current_time = current_event.time

    # Update integral of queue length over time
    delta = current_time - last_event_time
    area_under_qt += len(queue) * delta
    last_event_time = current_time

    if current_event.event_type == START:
        # Schedule first arrival
        inter_arrival = random.expovariate(arrival_rate)
        event_list = insert_event_ordered(event_list, EventNode(current_time + inter_arrival, ARRIVAL))

    elif current_event.event_type == ARRIVAL:
        packets_arrived += 1
        if not server_busy:
            # Server free: start service immediately
            server_busy = True
            service_time = random.expovariate(service_rate)
            # total time in system for this packet includes no wait, just service
            if packets_arrived > warm_up_packets:
                total_time_in_system += service_time

            event_list = insert_event_ordered(event_list, EventNode(current_time + service_time, DEPARTURE))
        else:
            # Server busy: join queue
            queue.append(current_time)  # store arrival time for waiting time calculation

        # Schedule next arrival
        inter_arrival = random.expovariate(arrival_rate)
        event_list = insert_event_ordered(event_list, EventNode(current_time + inter_arrival, ARRIVAL))

    elif current_event.event_type == DEPARTURE:
        packets_served += 1

        if len(queue) == 0:
            server_busy = False
        else:
            # Start service for next packet in queue
            arrival_time_of_next = queue.pop(0)
            waiting_time = current_time - arrival_time_of_next
            if packets_served > warm_up_packets:
                total_waiting_time += waiting_time
            service_time = random.expovariate(service_rate)
            if packets_served > warm_up_packets:
                total_time_in_system += waiting_time + service_time
            event_list = insert_event_ordered(event_list, EventNode(current_time + service_time, DEPARTURE))

# Compute statistics excluding warm-up packets
effective_packets = packets_served - warm_up_packets
simulation_time = current_time - last_event_time + (area_under_qt / max(len(queue), 1))  # approximate total time

average_queue_length = area_under_qt / current_time
average_waiting_time = total_waiting_time / effective_packets
average_time_in_system = total_time_in_system / effective_packets
server_utilization = 1 - (sum([node.time for node in queue]) / current_time)  # rough estimate
server_utilization = (arrival_rate / service_rate)  # theoretical utilization (better to use this)

# Analytical results for M/M/1
rho = arrival_rate / service_rate
Lq_analytical = (rho ** 2) / (1 - rho)
Wq_analytical = Lq_analytical / arrival_rate
Ls_analytical = rho / (1 - rho)
Ws_analytical = Ls_analytical / arrival_rate

# Print results
print(f"Packets served (excluding warm-up): {effective_packets}")
print(f"Average queue length (sim): {average_queue_length:.4f} packets")
print(f"Average waiting time in queue (sim): {average_waiting_time:.4f} time units")
print(f"Average time in system (sim): {average_time_in_system:.4f} time units")
print(f"Server utilization (theoretical): {rho:.4f} ({rho * 100:.2f}%)")

print("\n--- Analytical results ---")
print(f"Average queue length (theoretical): {Lq_analytical:.4f} packets")
print(f"Average waiting time in queue (theoretical): {Wq_analytical:.4f} time units")
print(f"Average number in system (theoretical): {Ls_analytical:.4f} packets")
print(f"Average time in system (theoretical): {Ws_analytical:.4f} time units")