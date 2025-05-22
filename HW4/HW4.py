# Davide Martini [257016]
# Giulio Spaliviero [258789]
import random

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as st
from scipy.ndimage import fourier_ellipsoid

np.random.seed(76) # Reproducibility, change for a different random realization

# Events
EVENT_ARRIVAL = "ARRIVAL"
EVENT_DEPARTURE = "DEPARTURE"
EVENT_START = "START"
EVENT_END = "END"

# EVENT class
class Event:
    def __init__(self, event_type, timestamp):
        self.type = event_type
        self.time = timestamp
        self.next = None

def event_list_insertion(fel_head, new_event):
    if fel_head is None or new_event.time < fel_head.time:
        new_event.next = fel_head
        return new_event
    current = fel_head
    while current.next is not None and current.next.time < new_event.time:
        current = current.next
    new_event.next = current.next
    current.next = new_event
    return fel_head

# Parameters
arrival_rate = 1.0
service_rate = 2.0
simulation_duration = 100.0

# Simulation variables
server_busy = False
waiting_queue = []
event_list_head = None
current_time = 0.0

sum_waiting_times = 0.0
num_packets = 0
integral_queue_len = 0.0
last_event_time = 0.0
time_server_busy = 0.0

event_list_head = event_list_insertion(event_list_head, Event(EVENT_START, 0.0))
event_list_head = event_list_insertion(event_list_head, Event(EVENT_END, simulation_duration))

# Main loop
while event_list_head is not None:
    current_event = event_list_head
    event_list_head = event_list_head.next      # we advance the FEL
    current_time = current_event.time

    # Statistics updated for time averages (not fundamental)
    time_elapsed = current_time - last_event_time
    integral_queue_len += len(waiting_queue) * time_elapsed
    if server_busy:
        time_server_busy += time_elapsed
    last_event_time = current_time

    if current_event.type == EVENT_START:
        # Schedule the first packet arrival
        time_next_arrival = random.expovariate(arrival_rate)
        event_list_head = event_list_insertion(event_list_head, Event(EVENT_ARRIVAL, current_time + time_next_arrival))

    elif current_event.type == EVENT_ARRIVAL:
        if not server_busy:
            # Serve packet immediately
            server_busy = True
            service_time = random.expovariate(service_rate)
            event_list_head = event_list_insertion(event_list_head, Event(EVENT_DEPARTURE, current_time + service_time))
        else:
            waiting_queue.append(current_time)

        time_next_arrival = random.expovariate(arrival_rate)
        event_list_head = event_list_insertion(event_list_head, Event(EVENT_ARRIVAL, current_time + time_next_arrival))

    elif current_event.type == EVENT_DEPARTURE:
        num_packets += 1
        if len(waiting_queue) == 0:
            server_busy = False
        else:
            # Get in queue
            arrival_time = waiting_queue.pop(0)
            waiting_time = current_time - arrival_time
            sum_waiting_times += waiting_time
            service_time = random.expovariate(service_rate)
            event_list_head = event_list_insertion(event_list_head, Event(EVENT_DEPARTURE, current_time + service_time))

    elif current_event.type == EVENT_END:
        break


average_queue_len = integral_queue_len / current_time
average_waiting_time = sum_waiting_times / num_packets if num_packets > 0 else 0.0
server_use = time_server_busy / current_time

# Results for the M/M/1 queue implementation
print("Simulation results for the M/M/1 queue")
print(f'Total packets served: {num_packets}')
print(f'Average queue length: {average_queue_len:.3f}')
print(f'Average waiting time in queue: {average_waiting_time:.3f} [sec]')
print(f'Server utilization: {server_use:.3f}')