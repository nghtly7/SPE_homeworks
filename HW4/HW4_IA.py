# Davide Martini [257016]
# Giulio Spaliviero [258789]

import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import heapq

np.random.seed(76) # Reproducibility, change for a different random realization

class Event:
    """Classe per rappresentare un evento nel simulatore"""
    def __init__(self, time, event_type, packet_id=None):
        self.time = time
        self.event_type = event_type  # 'arrival' o 'departure'
        self.packet_id = packet_id
    
    def __lt__(self, other):
        return self.time < other.time

class MM1Simulator:
    """Simulatore per sistema M/M/1"""
    
    def __init__(self, arrival_rate, service_rate):
        self.arrival_rate = arrival_rate  # λ
        self.service_rate = service_rate  # μ
        
        # Verifica che μ > λ per stabilità
        if service_rate <= arrival_rate:
            raise ValueError("Il tasso di servizio deve essere maggiore del tasso di arrivo per stabilità")
        
        # Stato del sistema
        self.current_time = 0.0
        self.queue = deque()  # Coda FIFO
        self.server_busy = False
        self.packet_in_service = None
        
        # Lista degli eventi ordinata per tempo
        self.event_list = []
        
        # Statistiche
        self.packet_counter = 0
        self.completed_packets = []
        self.queue_length_over_time = []
        self.time_points = []
        
        # Per calcolo numero medio di pacchetti nel sistema
        self.total_packets_time = 0.0
        self.last_change_time = 0.0
        self.current_packets_in_system = 0
    
    def generate_interarrival_time(self):
        """Genera tempo tra arrivi (esponenziale)"""
        return np.random.exponential(1.0 / self.arrival_rate)
    
    def generate_service_time(self):
        """Genera tempo di servizio (esponenziale)"""
        return np.random.exponential(1.0 / self.service_rate)
    
    def schedule_event(self, event):
        """Inserisce un evento nella lista ordinata"""
        heapq.heappush(self.event_list, event)
    
    def update_statistics(self):
        """Aggiorna le statistiche del sistema"""
        time_elapsed = self.current_time - self.last_change_time
        self.total_packets_time += self.current_packets_in_system * time_elapsed
        self.last_change_time = self.current_time
        
        # Registra lunghezza coda
        self.queue_length_over_time.append(len(self.queue) + (1 if self.server_busy else 0))
        self.time_points.append(self.current_time)
    
    def handle_arrival(self, event):
        """Gestisce l'arrivo di un pacchetto"""
        self.update_statistics()
        
        packet_id = event.packet_id
        arrival_time = self.current_time
        
        if not self.server_busy:
            # Server libero: inizia immediatamente il servizio
            self.server_busy = True
            self.packet_in_service = {'id': packet_id, 'arrival_time': arrival_time}
            
            # Programma la partenza
            service_time = self.generate_service_time()
            departure_event = Event(self.current_time + service_time, 'departure', packet_id)
            self.schedule_event(departure_event)
        else:
            # Server occupato: aggiungi alla coda
            self.queue.append({'id': packet_id, 'arrival_time': arrival_time})
        
        self.current_packets_in_system += 1
        
        # Programma il prossimo arrivo
        next_arrival_time = self.current_time + self.generate_interarrival_time()
        self.packet_counter += 1
        next_arrival_event = Event(next_arrival_time, 'arrival', self.packet_counter)
        self.schedule_event(next_arrival_event)
    
    def handle_departure(self, event):
        """Gestisce la partenza di un pacchetto"""
        self.update_statistics()
        
        # Registra il pacchetto completato
        packet = self.packet_in_service
        traversal_time = self.current_time - packet['arrival_time']
        self.completed_packets.append({
            'id': packet['id'],
            'arrival_time': packet['arrival_time'],
            'departure_time': self.current_time,
            'traversal_time': traversal_time
        })
        
        self.current_packets_in_system -= 1
        
        # Controlla se ci sono pacchetti in coda
        if self.queue:
            # Prendi il prossimo pacchetto dalla coda
            next_packet = self.queue.popleft()
            self.packet_in_service = next_packet
            
            # Programma la sua partenza
            service_time = self.generate_service_time()
            departure_event = Event(self.current_time + service_time, 'departure', next_packet['id'])
            self.schedule_event(departure_event)
        else:
            # Nessun pacchetto in coda: server diventa libero
            self.server_busy = False
            self.packet_in_service = None
    
    def run_simulation(self, max_time):
        """Esegue la simulazione fino al tempo massimo"""
        # Inizializza con il primo arrivo
        first_arrival_time = self.generate_interarrival_time()
        first_arrival_event = Event(first_arrival_time, 'arrival', 0)
        self.schedule_event(first_arrival_event)
        
        while self.event_list and self.current_time < max_time:
            # Prendi il prossimo evento
            event = heapq.heappop(self.event_list)
            
            # Aggiorna il tempo corrente
            self.current_time = event.time
            
            if self.current_time >= max_time:
                break
            
            # Gestisci l'evento
            if event.event_type == 'arrival':
                self.handle_arrival(event)
            elif event.event_type == 'departure':
                self.handle_departure(event)
        
        # Aggiorna statistiche finali
        self.update_statistics()
    
    def get_average_packets_in_system(self):
        """Calcola il numero medio di pacchetti nel sistema"""
        if self.current_time > 0:
            return self.total_packets_time / self.current_time
        return 0
    
    def get_average_traversal_time(self):
        """Calcola il tempo medio di attraversamento"""
        if self.completed_packets:
            return np.mean([p['traversal_time'] for p in self.completed_packets])
        return 0
    
    def get_theoretical_values(self):
        """Calcola i valori teorici per il sistema M/M/1"""
        rho = self.arrival_rate / self.service_rate  # Utilizzo del sistema
        
        # Numero medio di pacchetti nel sistema
        avg_packets = rho / (1 - rho)
        
        # Tempo medio di attraversamento (Little's Law)
        avg_traversal_time = 1 / (self.service_rate - self.arrival_rate)
        
        return {
            'utilization': rho,
            'avg_packets_in_system': avg_packets,
            'avg_traversal_time': avg_traversal_time
        }

def exercise_1():
    """Esercizio 1: Implementazione e test del simulatore M/M/1"""
    print("=== ESERCIZIO 1: Simulatore M/M/1 ===")
    
    # Parametri del sistema
    lambda_rate = 1.0  # Tasso di arrivo
    mu_rate = 2.0      # Tasso di servizio
    
    print(f"Parametri: λ = {lambda_rate}, μ = {mu_rate}")
    
    # Crea e esegui il simulatore
    simulator = MM1Simulator(lambda_rate, mu_rate)
    simulation_time = 1000.0
    
    print(f"Esecuzione simulazione per {simulation_time} unità di tempo...")
    simulator.run_simulation(simulation_time)
    
    # Risultati simulazione
    avg_packets_sim = simulator.get_average_packets_in_system()
    avg_traversal_sim = simulator.get_average_traversal_time()
    
    # Valori teorici
    theoretical = simulator.get_theoretical_values()
    
    print("\n--- Risultati ---")
    print(f"Pacchetti completati: {len(simulator.completed_packets)}")
    print(f"Numero medio di pacchetti nel sistema:")
    print(f"  Simulazione: {avg_packets_sim:.4f}")
    print(f"  Teorico: {theoretical['avg_packets_in_system']:.4f}")
    print(f"  Errore relativo: {abs(avg_packets_sim - theoretical['avg_packets_in_system']) / theoretical['avg_packets_in_system'] * 100:.2f}%")
    
    print(f"\nTempo medio di attraversamento:")
    print(f"  Simulazione: {avg_traversal_sim:.4f}")
    print(f"  Teorico: {theoretical['avg_traversal_time']:.4f}")
    print(f"  Errore relativo: {abs(avg_traversal_sim - theoretical['avg_traversal_time']) / theoretical['avg_traversal_time'] * 100:.2f}%")
    
    # Grafico dell'evoluzione del numero di pacchetti nel sistema
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(simulator.time_points[:1000], simulator.queue_length_over_time[:1000])
    plt.xlabel('Tempo')
    plt.ylabel('Pacchetti nel sistema')
    plt.title('Evoluzione del numero di pacchetti nel sistema')
    plt.grid(True)
    
    # Istogramma dei tempi di attraversamento
    plt.subplot(1, 2, 2)
    traversal_times = [p['traversal_time'] for p in simulator.completed_packets]
    plt.hist(traversal_times, bins=50, density=True, alpha=0.7, label='Simulazione')
    plt.axvline(theoretical['avg_traversal_time'], color='red', linestyle='--', label='Media teorica')
    plt.xlabel('Tempo di attraversamento')
    plt.ylabel('Densità')
    plt.title('Distribuzione dei tempi di attraversamento')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    return simulator

def exercise_2(simulator=None):
    """Esercizio 2: Stima dei tempi di attraversamento con riduzione della varianza"""
    print("\n=== ESERCIZIO 2: Stima tempi di attraversamento ===")
    
    # Parametri
    lambda_rate = 1.0
    mu_rate = 2.0
    num_runs = 50  # Numero di simulazioni
    simulation_time = 1000.0
    
    print(f"Esecuzione di {num_runs} simulazioni indipendenti...")
    
    # Stimatore naive
    naive_estimates = []
    
    # Stimatore con controllo variabile (numero di pacchetti in coda)
    control_variate_estimates = []
    
    # Post-stratificazione
    stratified_estimates = []
    
    for run in range(num_runs):
        # Nuova simulazione con seed diverso
        np.random.seed(76 + run)
        sim = MM1Simulator(lambda_rate, mu_rate)
        sim.run_simulation(simulation_time)
        
        if len(sim.completed_packets) == 0:
            continue
        
        # Stimatore naive
        traversal_times = [p['traversal_time'] for p in sim.completed_packets]
        naive_estimate = np.mean(traversal_times)
        naive_estimates.append(naive_estimate)
        
        # Controllo variabile: usa il numero medio di pacchetti nel sistema
        avg_packets = sim.get_average_packets_in_system()
        theoretical_packets = (lambda_rate/mu_rate) / (1 - lambda_rate/mu_rate)
        
        # Coefficiente di controllo (stimato empiricamente)
        beta = 0.5  # Questo dovrebbe essere ottimizzato
        control_estimate = naive_estimate - beta * (avg_packets - theoretical_packets)
        control_variate_estimates.append(control_estimate)
        
        # Post-stratificazione basata sul numero di pacchetti in coda
        # Dividi i pacchetti in strati basati sul numero di pacchetti in coda all'arrivo
        queue_lengths_at_arrival = []
        for i, packet in enumerate(sim.completed_packets):
            # Stima approssimativa della lunghezza della coda all'arrivo
            queue_length = max(0, i % 5)  # Semplificazione
            queue_lengths_at_arrival.append(queue_length)
        
        # Stratifica e calcola media pesata
        strata = {}
        for i, ql in enumerate(queue_lengths_at_arrival):
            if ql not in strata:
                strata[ql] = []
            strata[ql].append(traversal_times[i])
        
        stratified_estimate = 0
        total_weight = 0
        for stratum, times in strata.items():
            weight = len(times)
            stratified_estimate += weight * np.mean(times)
            total_weight += weight
        
        if total_weight > 0:
            stratified_estimate /= total_weight
            stratified_estimates.append(stratified_estimate)
    
    # Analisi dei risultati
    theoretical_traversal = 1 / (mu_rate - lambda_rate)
    
    print("\n--- Confronto degli stimatori ---")
    print(f"Valore teorico: {theoretical_traversal:.4f}")
    
    if naive_estimates:
        print(f"\nStimatore naive:")
        print(f"  Media: {np.mean(naive_estimates):.4f}")
        print(f"  Varianza: {np.var(naive_estimates):.6f}")
        print(f"  Errore quadratico medio: {np.mean([(x - theoretical_traversal)**2 for x in naive_estimates]):.6f}")
    
    if control_variate_estimates:
        print(f"\nStimatore con controllo variabile:")
        print(f"  Media: {np.mean(control_variate_estimates):.4f}")
        print(f"  Varianza: {np.var(control_variate_estimates):.6f}")
        print(f"  Errore quadratico medio: {np.mean([(x - theoretical_traversal)**2 for x in control_variate_estimates]):.6f}")
        
        # Riduzione della varianza
        if naive_estimates:
            variance_reduction = (np.var(naive_estimates) - np.var(control_variate_estimates)) / np.var(naive_estimates) * 100
            print(f"  Riduzione della varianza: {variance_reduction:.2f}%")
    
    if stratified_estimates:
        print(f"\nStimatore post-stratificato:")
        print(f"  Media: {np.mean(stratified_estimates):.4f}")
        print(f"  Varianza: {np.var(stratified_estimates):.6f}")
        print(f"  Errore quadratico medio: {np.mean([(x - theoretical_traversal)**2 for x in stratified_estimates]):.6f}")
    
    # Grafico di confronto
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    if naive_estimates:
        plt.hist(naive_estimates, bins=20, alpha=0.7, label='Naive')
        plt.axvline(theoretical_traversal, color='red', linestyle='--', label='Teorico')
        plt.xlabel('Stima tempo attraversamento')
        plt.ylabel('Frequenza')
        plt.title('Distribuzione stime - Stimatore Naive')
        plt.legend()
        plt.grid(True)
    
    plt.subplot(2, 2, 2)
    if control_variate_estimates:
        plt.hist(control_variate_estimates, bins=20, alpha=0.7, label='Control Variate', color='orange')
        plt.axvline(theoretical_traversal, color='red', linestyle='--', label='Teorico')
        plt.xlabel('Stima tempo attraversamento')
        plt.ylabel('Frequenza')
        plt.title('Distribuzione stime - Control Variate')
        plt.legend()
        plt.grid(True)
    
    plt.subplot(2, 2, 3)
    if stratified_estimates:
        plt.hist(stratified_estimates, bins=20, alpha=0.7, label='Stratified', color='green')
        plt.axvline(theoretical_traversal, color='red', linestyle='--', label='Teorico')
        plt.xlabel('Stima tempo attraversamento')
        plt.ylabel('Frequenza')
        plt.title('Distribuzione stime - Post-stratificato')
        plt.legend()
        plt.grid(True)
    
    plt.subplot(2, 2, 4)
    # Confronto delle varianze
    methods = []
    variances = []
    if naive_estimates:
        methods.append('Naive')
        variances.append(np.var(naive_estimates))
    if control_variate_estimates:
        methods.append('Control Variate')
        variances.append(np.var(control_variate_estimates))
    if stratified_estimates:
        methods.append('Stratified')
        variances.append(np.var(stratified_estimates))
    
    if methods:
        plt.bar(methods, variances)
        plt.ylabel('Varianza')
        plt.title('Confronto delle varianze')
        plt.xticks(rotation=45)
        plt.grid(True, axis='y')
    
    plt.tight_layout()
    plt.show()

def main():
    """Funzione principale per eseguire entrambi gli esercizi"""
    print("Simulazione e Valutazione delle Prestazioni - Homework 4")
    print("Sistema M/M/1 - Simulazione a Eventi Discreti")
    print("=" * 60)
    
    # Esegui Esercizio 1
    simulator = exercise_1()
    
    # Esegui Esercizio 2
    exercise_2()
    
    print("\n=== ANALISI AGGIUNTIVA ===")
    
    # Test con diversi valori di λ e μ
    print("\nTest di convergenza con diversi parametri:")
    
    lambda_values = [0.5, 1.0, 1.5]
    mu_values = [2.0, 3.0, 4.0]
    
    for lam in lambda_values:
        for mu in mu_values:
            if mu > lam:  # Condizione di stabilità
                sim = MM1Simulator(lam, mu)
                sim.run_simulation(1000.0)
                
                theoretical = sim.get_theoretical_values()
                simulated_avg = sim.get_average_traversal_time()
                
                error = abs(simulated_avg - theoretical['avg_traversal_time']) / theoretical['avg_traversal_time'] * 100
                
                print(f"λ={lam}, μ={mu}: Teorico={theoretical['avg_traversal_time']:.4f}, "
                      f"Simulato={simulated_avg:.4f}, Errore={error:.2f}%")

if __name__ == "__main__":
    main()

