import numpy as np

from src.position import Position

class Cell:
    def __init__(self, position, state):
        self.position = position  # Position of the cell in the grid
        self.received_signals = []  # List to store received signals
        self.state = state  # State of the cell (e.g., active, inactive)

    def update_state(self, new_state):
        self.state = new_state

    def get_state(self):
        return self.state

    def get_position(self):
        return self.position

    def get_received_signals(self):
        return self.received_signals

    def receive_signal(self, signal):
        # signal is a tuple containing the identifier of the signal and its strength
        # if the signal id is already in the received_signals list, we update its strength; otherwise, we add it to
        # the list
        found = False
        for i, (signal_id, strength) in enumerate(self.received_signals):
            if signal_id == signal[0]:
                self.received_signals[i] = (signal_id, strength + signal[1])
                found = True
                break

            # if the signal id is not found in the received_signals list, we add it to the list
        if not found:
            self.received_signals.append(signal)

        # sort the received_signals list by signal strength in descending order
        self.received_signals.sort(key=lambda x: x[1], reverse=True)

