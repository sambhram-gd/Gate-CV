import collections
import numpy as np

class Component:
    def __init__(self, pos, type_name):
        self.pos = pos # (x, y) center
        self.type = type_name
        self.value = False
        
        # Pins
        self.input_pins = [] # List of (rel_x, rel_y)
        self.output_pins = [] # List of (rel_x, rel_y)
        
        # State
        self.connected_inputs = [] # List of connected Components or None
        self.manual_inputs = []    # List of boolean values for manual override

class Gate(Component):
    def __init__(self, pos, type_name):
        super().__init__(pos, type_name)
        
        if type_name == "AND":
            self.input_pins = [(-30, -15), (-30, 15)]
            self.output_pins = [(30, 0)]
        elif type_name == "OR":
            self.input_pins = [(-30, -15), (-30, 15)]
            self.output_pins = [(30, 0)]
        elif type_name == "NOT":
            self.input_pins = [(-30, 0)]
            self.output_pins = [(30, 0)]
            
        self.connected_inputs = [None] * len(self.input_pins)
        self.manual_inputs = [False] * len(self.input_pins)
    
    def evaluate(self):
        # Calculate Input Values
        current_input_values = []
        for i in range(len(self.input_pins)):
            if self.connected_inputs[i]:
                current_input_values.append(self.connected_inputs[i].value)
            else:
                current_input_values.append(self.manual_inputs[i])
        
        if self.type == "AND":
            # Default to False if no inputs, but if we have inputs check all
            self.value = all(current_input_values)
        elif self.type == "OR":
            self.value = any(current_input_values)
        elif self.type == "NOT":
            # Invert first input
            if current_input_values:
                self.value = not current_input_values[0]
            else:
                self.value = True
        return self.value

class Wire:
    def __init__(self, start_pos, end_pos):
        self.start_pos = start_pos
        self.end_pos = end_pos
        self.start_comp = None # Component connected at start (Source)
        self.end_comp = None   # Component connected at end (Destination)
        self.end_pin_idx = -1  # Which pin on the destination
        self.value = False

class Circuit:
    def __init__(self):
        self.components = []
        self.wires = []
        self.history = []     
        self.redo_stack = []

    def save_state(self):
        import copy
        # Deepcopy is essential but standard deepcopy might struggle with recursive references if not careful.
        # However, our structure is circular (comp->input->comp).
        # Pickle/Deepcopy handles circular refs, so it should be fine.
        state = {
            'components': copy.deepcopy(self.components),
            'wires': copy.deepcopy(self.wires)
        }
        self.history.append(state)
        self.redo_stack = []
        if len(self.history) > 20: 
            self.history.pop(0)

    def undo(self):
        if self.history:
            import copy
            current_state = {
                'components': copy.deepcopy(self.components),
                'wires': copy.deepcopy(self.wires)
            }
            self.redo_stack.append(current_state)
            
            state = self.history.pop()
            self.components = state['components']
            self.wires = state['wires']

    def redo(self):
        if self.redo_stack:
            import copy
            current_state = {
                'components': copy.deepcopy(self.components),
                'wires': copy.deepcopy(self.wires)
            }
            self.history.append(current_state)
            
            state = self.redo_stack.pop()
            self.components = state['components']
            self.wires = state['wires']

    def add_component(self, type_name, pos):
        self.save_state()
        comp = Gate(pos, type_name)
        self.components.append(comp)
        return comp

    print("Adding Wire") # Debug
    def add_wire(self, start_arg, end_arg, source_pin=0, dest_pin=0):
        self.save_state()
        
        # CASE 1: Explicit Connection (Component, Component, PinIdx, PinIdx)
        if hasattr(start_arg, 'pos') and hasattr(end_arg, 'pos'):
             # Determine positions for visualization
             start_comp = start_arg
             end_comp = end_arg
             
             # Get absolute positions of pins
             sx, sy = start_comp.pos[0] + start_comp.output_pins[source_pin][0], start_comp.pos[1] + start_comp.output_pins[source_pin][1]
             ex, ey = end_comp.pos[0] + end_comp.input_pins[dest_pin][0], end_comp.pos[1] + end_comp.input_pins[dest_pin][1]
             
             wire = Wire((int(sx), int(sy)), (int(ex), int(ey)))
             self.wires.append(wire)
             
             # Create Logic Link
             end_comp.connected_inputs[dest_pin] = start_comp
             wire.start_comp = start_comp
             wire.end_comp = end_comp
             wire.end_pin_idx = dest_pin
             return wire

        # CASE 2: Coordinate-based (Pos, Pos) - Legacy/Drawing
        start_pos = start_arg
        end_pos = end_arg
        
        wire = Wire(start_pos, end_pos)
        self.wires.append(wire)
        
        # Connect logic (Search for components near endpoints)
        start_info = self.find_pin_near(start_pos)
        end_info = self.find_pin_near(end_pos)

        # Logic: Wire goes from Output (Source) -> Input (Destination)
        source = None
        dest = None
        dest_pin = -1

        if start_info and start_info[1] == "output":
            source = start_info[0]
            # source_pin = start_info[2] # Ideally store this too?
        elif end_info and end_info[1] == "output":
            source = end_info[0]
            
        if start_info and start_info[1] == "input":
            dest = start_info[0]
            dest_pin = start_info[2]
        elif end_info and end_info[1] == "input":
            dest = end_info[0]
            dest_pin = end_info[2]
            
        if source and dest:
            # Make connection
            dest.connected_inputs[dest_pin] = source
            wire.start_comp = source
            wire.end_comp = dest
            wire.end_pin_idx = dest_pin
                
        return wire

    def find_pin_near(self, pos, radius=40):
        # Returns (comp, type, pin_index)
        for comp in self.components:
             cx, cy = comp.pos
             # Check Input Pins
             for i, pin in enumerate(comp.input_pins):
                 px, py = cx + pin[0], cy + pin[1]
                 if np.hypot(px - pos[0], py - pos[1]) < radius:
                     return (comp, "input", i)
            
             # Check Output Pins
             for i, pin in enumerate(comp.output_pins):
                 px, py = cx + pin[0], cy + pin[1]
                 if np.hypot(px - pos[0], py - pos[1]) < radius:
                     return (comp, "output", i)
        return None

    def evaluate(self):
        # Propagate signals
        for _ in range(3): 
            for comp in self.components:
                comp.evaluate()
        
        # Update wires
        for wire in self.wires:
            if wire.start_comp:
                wire.value = wire.start_comp.value

    def toggle_component(self, pos):
        # Now we check if we clicked a specific pin
        info = self.find_pin_near(pos, radius=40)
        if info:
            comp, type_, idx = info
            if type_ == "input":
                # Toggle manual input state
                comp.manual_inputs[idx] = not comp.manual_inputs[idx]
                return True
        return False
