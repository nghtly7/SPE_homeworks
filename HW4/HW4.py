# Davide Martini [257016]
# Giulio Spaliviero [258789]

import random
import numpy as np

np.random.seed(76) # Reproducibility, change for a different random realization

# Event types
ARRIVAL = "ARRIVAL"
DEPARTURE = "DEPARTURE"
START = "START"
END = "END"

# Event structure with type and timestamp
class Event:
    def __init__(self, typ, t):
        self.type = typ
        self.time = t
        self.next = None

# Insert a new event in the FEL while maintain chronological order
def ins_event(head, new_event):
    if head is None or new_event.time < head.time:
        new_event.next = head
        return new_event
    cur = head
    while cur.next is not None and cur.next.time < new_event.time:
        cur = cur.next
    new_event.next = cur.next
    cur.next = new_event
    return head

# M/M/1 system function
def mm1_sim(lmbd, mu, dur):
    # Simulation state variables
    srv_busy = False
    waiting_q = []
    event_list_head = None
    cur_time = 0.0

    # Metrics for check performance
    sum_wait_times = 0.0
    num_packets = 0
    integral_queue_len = 0.0
    prev_evn_t = 0.0
    t_srv_busy = 0.0

    # List of timestamps, packets in sys
    packets_in_sys_over_t =[]

    # Inizialization of the list
    event_list_head = ins_event(event_list_head, Event(START, 0.0))
    event_list_head = ins_event(event_list_head, Event(END, dur))

    # Pop the next event from the FEL
    while event_list_head is not None:
        cur_event = event_list_head
        event_list_head = event_list_head.next      # we advance the FEL
        cur_time = cur_event.time

        # Statistics updated for time averages (not fundamental)
        delta_t = cur_time - prev_evn_t
        integral_queue_len += len(waiting_q) * delta_t
        if srv_busy:
            t_srv_busy += delta_t
        prev_evn_t = cur_time

        # Track the number of packets in the system at cur_time
        packets_in_sys = len(waiting_q) + (1 if srv_busy else 0)
        packets_in_sys_over_t.append((cur_time, packets_in_sys))

        if cur_event.type == START:
            # Schedule the first packet arrival (t=0)
            t_next_arr = random.expovariate(lmbd)
            event_list_head = ins_event(event_list_head, Event(ARRIVAL, cur_time + t_next_arr))

        elif cur_event.type == ARRIVAL:
            if not srv_busy:
                # Serve packet immediately if not busy
                srv_busy = True
                svc_t = random.expovariate(mu)
                event_list_head = ins_event(event_list_head, Event(DEPARTURE, cur_time + svc_t))
            else:
                waiting_q.append(cur_time)      # packet in waiting queue

            # Schedule next arrival
            t_next_arr = random.expovariate(lmbd)
            event_list_head = ins_event(event_list_head, Event(ARRIVAL, cur_time + t_next_arr))

        elif cur_event.type == DEPARTURE:
            num_packets += 1
            if len(waiting_q) == 0:
                srv_busy = False
            else:
                # Get in queue
                arr_time = waiting_q.pop(0)
                waiting_time = cur_time - arr_time
                sum_wait_times += waiting_time
                svc_t = random.expovariate(mu)
                event_list_head = ins_event(event_list_head, Event(DEPARTURE, cur_time + svc_t))

        elif cur_event.type == END:
            break           # End of simulation

    # Final statistics
    avg_q_len = integral_queue_len / cur_time
    avg_wait_time = sum_wait_times / num_packets if num_packets > 0 else 0.0
    util = t_srv_busy / cur_time

    # Results for the M/M/1 queue implementation
    return {
        'num_packets': num_packets,
        'average_queue_length': avg_q_len,
        'average_waiting_time': avg_wait_time,
        'server_utilization': util,
        'packets_in_sys_over_t': packets_in_sys_over_t
}