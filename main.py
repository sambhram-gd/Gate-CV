import cv2
import numpy as np
import time
from hand_tracking import HandDetector
from shape_recognition import ShapeClassifier
from circuit import Circuit

def draw_ui(img, selected_tool):
    # UI Header Background
    cv2.rectangle(img, (0, 0), (1280, 80), (50, 50, 50), cv2.FILLED)
    
    buttons = [
        {"name": "AND", "pos": (20, 10), "size": (80, 60), "color": (100, 100, 100)},
        {"name": "OR", "pos": (110, 10), "size": (80, 60), "color": (100, 100, 100)},
        {"name": "NOT", "pos": (200, 10), "size": (80, 60), "color": (100, 100, 100)},
        {"name": "WIRE", "pos": (290, 10), "size": (80, 60), "color": (100, 100, 100)},
        {"name": "UNDO", "pos": (900, 10), "size": (80, 60), "color": (50, 50, 150)},
        {"name": "REDO", "pos": (990, 10), "size": (80, 60), "color": (50, 50, 150)},
        {"name": "CLEAR", "pos": (1100, 10), "size": (100, 60), "color": (0, 0, 255)},
    ]
    
    for btn in buttons:
        x, y = btn["pos"]
        w, h = btn["size"]
        color = btn["color"]
        
        # Highlight selected
        if btn["name"] == selected_tool:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), cv2.FILLED)
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), 2)
        else:
            cv2.rectangle(img, (x, y), (x + w, y + h), color, cv2.FILLED)
            
        font_scale = 1.5 if len(btn["name"]) > 3 else 2
        cv2.putText(img, btn["name"], (x + 10, y + 40), cv2.FONT_HERSHEY_PLAIN, font_scale, (255, 255, 255), 2)
        
    return buttons

def main():
    # Try opening camera (Index 0, then 1)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Warning: Could not open Camera 0. Trying Camera 1...")
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("Error: Could not open any camera.")
            return

    # Set width and height
    cap.set(3, 1280)
    cap.set(4, 720)

    detector = HandDetector(max_hands=1, detection_con=0.8)
    classifier = ShapeClassifier()
    circuit = Circuit()
    
    xp, yp = 0, 0
    imgCanvas = np.zeros((720, 1280, 3), np.uint8)
    current_stroke = []
    pinch_active = False
    
    # Hover-Hold State
    hover_start_time = 0
    last_hovered_pin = None # (comp_idx, pin_idx)
    pin_toggle_cooldown = False
    wire_start_node = None # For creating wires
    
    selected_tool = "AND" # Default (Changed from WIRE as default since we have context wire creation)
    
    while True:
        success, img = cap.read()
        if not success:
            print("Error: Failed to read frame from camera.")
            break
        
        # Flip image for mirror view
        img = cv2.flip(img, 1)

        # Detect Hand
        img = detector.find_hands(img)
        lm_list = detector.find_position(img, draw=False)
        
        # Draw UI
        buttons = draw_ui(img, selected_tool)
        
        # Debug Landmarks
        # if len(lm_list) != 0:
        #      x,y = lm_list[8][1:]
        #      cv2.putText(img, f"Idx: {x},{y}", (500, 100), cv2.FONT_HERSHEY_PLAIN, 1, (255,255,255), 1)

        if len(lm_list) != 0:
            x1, y1 = lm_list[8][1:]  # Index finger tip
            x2, y2 = lm_list[12][1:] # Middle finger tip
            
            # Check which fingers are up
            fingers = detector.fingers_up(lm_list)
            
            # ---------------------------------------------------------
            # 0. ERASER MODE (All Fingers Up / Open Palm)
            # ---------------------------------------------------------
            if all(f == 1 for f in fingers):
                # Eraser Logic: Remove components/wires near index finger
                cv2.circle(img, (x1, y1), 30, (0, 0, 255), 2)
                cv2.putText(img, "Eraser Active", (50, 150), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
                
                # Check for deletion
                # Wires
                wires_to_remove = []
                for wire in circuit.wires:
                     d1 = np.hypot(x1 - wire.start_pos[0], y1 - wire.start_pos[1])
                     d2 = np.hypot(x1 - wire.end_pos[0], y1 - wire.end_pos[1])
                     if d1 < 30 or d2 < 30:
                         wires_to_remove.append(wire)
                
                # Components
                comps_to_remove = []
                for comp in circuit.components:
                    d = np.hypot(x1 - comp.pos[0], y1 - comp.pos[1])
                    if d < 30:
                        comps_to_remove.append(comp)

                if wires_to_remove or comps_to_remove:
                    circuit.save_state() # Save before delete
                    for w in wires_to_remove:
                        if w in circuit.wires: circuit.wires.remove(w)
                    for c in comps_to_remove:
                        if c in circuit.components: circuit.components.remove(c)
                    imgCanvas = np.zeros((720, 1280, 3), np.uint8) # Clear and redraw

                # Reset state if we were doing something else
                pinch_active = False 

            # ---------------------------------------------------------
            # 1. ZONE-BASED INTERACTION (Index Finger Only)
            # ---------------------------------------------------------
            elif len(lm_list) != 0:
                # Check Pinch (Thumb + Index)
                x_thumb, y_thumb = lm_list[4][1:]
                dist_pinch = np.hypot(x1 - x_thumb, y1 - y_thumb)
                is_pinching = dist_pinch < 40

                # --- HEADER ZONE (Selection) ---
                if y1 < 80:
                    cv2.rectangle(img, (0, 0), (1280, 80), (100, 100, 100), 2) # Highlight header
                    
                    found_hover = False
                    for btn in buttons:
                        bx, by = btn["pos"]
                        bw, bh = btn["size"]
                        if bx < x1 < bx + bw and by < y1 < by + bh:
                            found_hover = True
                            # Visual Feedback
                            cv2.rectangle(img, (bx, by), (bx+bw, by+bh), (200, 200, 200), 3)
                            
                            # LOGIC:
                            # Tools (AND, OR, NOT, WIRE) -> Select on HOVER
                            if btn["name"] in ["AND", "OR", "NOT", "WIRE"]:
                                selected_tool = btn["name"]
                            
                            # Actions (UNDO, REDO, CLEAR) -> Select on CLICK (Pinch)
                            elif btn["name"] in ["UNDO", "REDO", "CLEAR"]:
                                if is_pinching:
                                     if not pinch_active:
                                        pinch_active = True
                                        print(f"Clicked: {btn['name']}")
                                        if btn["name"] == "CLEAR":
                                            circuit.save_state()
                                            circuit.components = []
                                            circuit.wires = []
                                            imgCanvas = np.zeros((720, 1280, 3), np.uint8)
                                        elif btn["name"] == "UNDO":
                                            circuit.undo()
                                            imgCanvas = np.zeros((720, 1280, 3), np.uint8) 
                                        elif btn["name"] == "REDO":
                                            circuit.redo()
                                            imgCanvas = np.zeros((720, 1280, 3), np.uint8)
                    
                    if not is_pinching:
                        pinch_active = False # Reset click latch if released
                
                # --- WORKSPACE ZONE (Action) ---
                else:
                    # GHOST / CURSOR LOGIC
                    cx, cy = x1, y1
                    
                    # 1. PLACING GATES
                    if selected_tool in ["AND", "OR", "NOT"]:
                        # Draw Ghost
                        color_ghost = (0, 255, 0) if is_pinching else (200, 200, 200)
                        if selected_tool == "AND":
                            cv2.rectangle(img, (cx-30, cy-30), (cx+30, cy+30), color_ghost, 2)
                            cv2.putText(img, "AND", (cx-20, cy), cv2.FONT_HERSHEY_PLAIN, 1, color_ghost, 1)
                        elif selected_tool == "OR":
                            cv2.circle(img, (cx, cy), 30, color_ghost, 2)
                            cv2.putText(img, "OR", (cx-10, cy), cv2.FONT_HERSHEY_PLAIN, 1, color_ghost, 1)
                        elif selected_tool == "NOT":
                            pts = np.array([[cx, cy-30], [cx-30, cy+30], [cx+30, cy+30]], np.int32).reshape((-1,1,2))
                            cv2.polylines(img, [pts], True, color_ghost, 2)
                            cv2.putText(img, "NOT", (cx-10, cy+10), cv2.FONT_HERSHEY_PLAIN, 1, color_ghost, 1)
                        
                        # Placement Logic (Pinch to Place)
                        if is_pinching:
                            if not pinch_active:
                                circuit.add_component(selected_tool, (cx, cy))
                                pinch_active = True # One-shot placement
                        else:
                            pinch_active = False

                    # 2. DRAWING WIRES
                    elif selected_tool == "WIRE":
                        cv2.circle(img, (x1, y1), 5, (255, 0, 255), cv2.FILLED)
                        
                        if is_pinching:
                            if not pinch_active:
                                # Start new wire
                                xp, yp = x1, y1
                                current_stroke = [(x1, y1)]
                                pinch_active = True
                            else:
                                # Continue drawing
                                cv2.line(img, (xp, yp), (x1, y1), (255, 0, 255), 2) # Visual preview
                                xp, yp = x1, y1
                                if is_pinching: # Store points only while holding
                                     current_stroke.append((x1, y1))
                        else:
                            # Released
                            if pinch_active:
                                # Finish wire
                                if len(current_stroke) > 5: # Min length
                                    start_pt = current_stroke[0]
                                    end_pt = current_stroke[-1]
                                    circuit.add_wire(start_pt, end_pt)
                                    imgCanvas = np.zeros((720, 1280, 3), np.uint8) # Clear (circuit draws wires)
                                pinch_active = False
                                current_stroke = []

                    # 3. INTERACTION (Toggle Switches)
                    # Even if tool is selected, if we pinch NEAR an input component, toggle it?
                    # Or maybe only if NO tool is selected? 
                    # Let's say: If we pinch near a component, we Interact. 
                    # But if we have a Gate selected, we probably want to place it.
                    # Priority: Placement/Drawing > Interaction?
                    # Or maybe have a specific "HAND" tool?
                    # For now: If hovering existing component, prioritize interaction logic?
                    # Simplified: Always check interaction if Pinching.
                    
                    # 3. INTERACTION: HOVER-HOLD TO TOGGLE INPUTS & CREATE WIRES
                    
                    found_pin_hover = False
                    current_pin_id = None # Tuple (type, comp_index, pin_index)
                    
                    # A. Check Inputs (Toggle)
                    for c_idx, comp in enumerate(circuit.components):
                         cx_comp, cy_comp = comp.pos
                         for p_idx, pin in enumerate(comp.input_pins):
                             px, py = cx_comp + pin[0], cy_comp + pin[1]
                             if np.hypot(x1 - px, y1 - py) < 30:
                                 found_pin_hover = True
                                 current_pin_id = ("input", c_idx, p_idx)
                                 
                                 if wire_start_node: # IF DRAGGING WIRE -> Snap to this input
                                     cv2.circle(img, (px, py), 20, (0, 255, 0), 2)
                                     cv2.putText(img, "Hold to Connect", (px-80, py-40), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 0), 1)
                                 else: # Normal Toggle
                                     cv2.circle(img, (px, py), 15, (255, 255, 255), 2)
                                     cv2.putText(img, "Hold to Toggle", (px-60, py-30), cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 1)
                                 break
                         if found_pin_hover: break
                    
                    # B. Check Outputs (Create Wire)
                    if not found_pin_hover:
                        for c_idx, comp in enumerate(circuit.components):
                             cx_comp, cy_comp = comp.pos
                             for p_idx, pin in enumerate(comp.output_pins):
                                 px, py = cx_comp + pin[0], cy_comp + pin[1]
                                 if np.hypot(x1 - px, y1 - py) < 30:
                                     found_pin_hover = True
                                     current_pin_id = ("output", c_idx, p_idx)
                                     cv2.circle(img, (px, py), 15, (255, 255, 255), 2)
                                     cv2.putText(img, "Hold to Connect", (px-60, py-30), cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 1)
                                     break
                             if found_pin_hover: break

                    # C. Handle Hover Logic
                    if found_pin_hover:
                         type_, c_idx, p_idx = current_pin_id
                         
                         if current_pin_id == last_hovered_pin:
                             # Still hovering same pin
                             if not pin_toggle_cooldown:
                                 elapsed = time.time() - hover_start_time
                                 
                                 # 1. INPUT PIN LOGIC
                                 if type_ == "input":
                                     if wire_start_node: 
                                         # ACTION: COMPLETE WIRE (Connect)
                                         angle = int((elapsed / 1.0) * 360)
                                         cv2.ellipse(img, (px, py), (20, 20), -90, 0, angle, (255, 0, 0), 3) # Blue loading
                                         
                                         if elapsed >= 1.0:
                                             # CONNECT!
                                             dest_comp = circuit.components[c_idx]
                                             source_comp = wire_start_node[2]
                                             source_idx = wire_start_node[3]
                                             
                                             circuit.add_wire(source_comp, dest_comp, source_idx, p_idx)
                                             
                                             wire_start_node = None # Wire Done
                                             pin_toggle_cooldown = True
                                             cv2.putText(img, "CONNECTED", (px, py-50), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
                                             
                                     else:
                                         # ACTION: TOGGLE INPUT
                                         angle = int((elapsed / 1.0) * 360)
                                         cv2.ellipse(img, (px, py), (20, 20), -90, 0, angle, (0, 255, 255), 3) # Yellow loading
                                         if elapsed >= 1.0:
                                             comp = circuit.components[c_idx]
                                             comp.manual_inputs[p_idx] = not comp.manual_inputs[p_idx]
                                             pin_toggle_cooldown = True
                                             cv2.rectangle(img, (px-50, py-50), (px+50, py+50), (255, 255, 255), cv2.FILLED) 

                                 # 2. OUTPUT PIN LOGIC
                                 elif type_ == "output": 
                                     # ACTION: START WIRE
                                     angle = int((elapsed / 1.0) * 360)
                                     cv2.ellipse(img, (px, py), (20, 20), -90, 0, angle, (255, 100, 0), 3) # Orange loading
                                     if elapsed >= 1.0:
                                         wire_start_node = list(comp.output_pins[p_idx]) 
                                         comp = circuit.components[c_idx]
                                         gx, gy = comp.pos[0] + wire_start_node[0], comp.pos[1] + wire_start_node[1]
                                         wire_start_node = (gx, gy, circuit.components[c_idx], p_idx) 
                                         
                                         pin_toggle_cooldown = True
                                         cv2.putText(img, "WIRE STARTED", (gx, gy-50), cv2.FONT_HERSHEY_PLAIN, 2, (255, 100, 0), 2)

                         else:
                             # New Hover
                             hover_start_time = time.time()
                             last_hovered_pin = current_pin_id
                             pin_toggle_cooldown = False
                    else:
                        last_hovered_pin = None
                        pin_toggle_cooldown = False

                    # D. Handle Wire Dragging (Visual Only)
                    if wire_start_node:
                        start_pos = (wire_start_node[0], wire_start_node[1])
                        cv2.line(img, start_pos, (x1, y1), (255, 0, 255), 3)
                        cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
                        # No pinch connection logic here anymore
                        
                        # Cancel Wire if Pinch in empty space? Or just pinch on top bar 'CLEAR'?
                        # Let's interact with CLEAR button to cancel? Or just 'Escape' gesture?
                        # For now, maybe double pinch? 
                        pass
                         
        circuit.evaluate()
        
        # Thumbs Up Detection (Simplified)
        if len(lm_list) != 0:
            is_thumbs_up = (fingers[0] == 1 and fingers[1] == 0 and fingers[2] == 0)
            
            if is_thumbs_up:
                # Display Analysis Overlay
                cv2.rectangle(img, (400, 50), (880, 200), (0, 0, 0), cv2.FILLED)
                cv2.rectangle(img, (400, 50), (880, 200), (0, 255, 0), 2)
                
                # Calculate "Final Output" - simplistic: any output pin not connected to another input?
                # Or just show the value of the last added component?
                # Let's show TOTAL ACTIVE Outputs (High)
                active_outputs = 0
                total_outputs = 0
                for comp in circuit.components:
                    if comp.value: active_outputs += 1
                    total_outputs += 1
                
                status_text = "SIMULATION: ON"
                cv2.putText(img, status_text, (420, 100), cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 0), 3)
                
                # Show Last Component Value as "Result"
                if circuit.components:
                    last_comp = circuit.components[-1]
                    res_val = "HIGH" if last_comp.value else "LOW"
                    res_color = (0, 255, 0) if last_comp.value else (0, 0, 255)
                    cv2.putText(img, f"OUTPUT: {res_val}", (420, 160), cv2.FONT_HERSHEY_PLAIN, 3, res_color, 3)

        # Redraw Circuit Components & Wires (Refined Visuals)
        for wire in circuit.wires:
            # Color based on value
            color = (0, 255, 0) if wire.value else (0, 0, 150) # Green vs Dark Red
            cv2.line(imgCanvas, wire.start_pos, wire.end_pos, color, 3)
            
        for comp in circuit.components:
            cx, cy = comp.pos
            color = (0, 255, 0) if comp.value else (0, 0, 150)
            
            # --- Draw Input Pins (with State Color) ---
            for i, pin in enumerate(comp.input_pins):
                px, py = cx + pin[0], cy + pin[1]
                
                # Determine Pin State Color
                pin_val = False
                if comp.connected_inputs[i]:
                    pin_val = comp.connected_inputs[i].value
                else:
                    pin_val = comp.manual_inputs[i]
                
                pin_color = (0, 255, 0) if pin_val else (0, 0, 255) # Bright Red/Green
                
                radius = 8
                # Highlight if selected as drag target
                if wire_start_node:
                     radius = 12
                     cv2.circle(imgCanvas, (px, py), 16, (255, 255, 0), 2) # Target ring
                
                cv2.circle(imgCanvas, (px, py), radius, pin_color, -1) 
                
                # HOVER EFFECT (Reuse Logic visual? No, main loop handles hover)
                
                cv2.line(imgCanvas, (px, py), (cx-20 if comp.type!="NOT" else cx-20, py), color, 2)

            # --- IEEE Standard Gate Symbols ---
            if comp.type == "AND":
                # Hitbox replacement
                cv2.rectangle(img, (cx-30, cy-30), (cx+30, cy+30), color, 1)
                
                # Canvas Draw
                cv2.line(imgCanvas, (cx-25, cy-25), (cx-25, cy+25), color, 2)
                cv2.line(imgCanvas, (cx-25, cy-25), (cx, cy-25), color, 2)
                cv2.line(imgCanvas, (cx-25, cy+25), (cx, cy+25), color, 2)
                cv2.ellipse(imgCanvas, (cx, cy), (25, 25), 270, 0, 180, color, 2)
                cv2.putText(imgCanvas, "AND", (cx-20, cy+5), cv2.FONT_HERSHEY_PLAIN, 1, color, 1)

            elif comp.type == "OR":
                cv2.circle(img, (cx, cy), 30, color, 1) 
                cv2.ellipse(imgCanvas, (cx-30, cy), (15, 30), 0, -90, 90, color, 2)
                pts_top = np.array([ [cx-30, cy-30], [cx+10, cy-25], [cx+30, cy] ], np.int32).reshape((-1, 1, 2))
                cv2.polylines(imgCanvas, [pts_top], False, color, 2)
                pts_bot = np.array([ [cx-30, cy+30], [cx+10, cy+25], [cx+30, cy] ], np.int32).reshape((-1, 1, 2))
                cv2.polylines(imgCanvas, [pts_bot], False, color, 2)
                
            elif comp.type == "NOT":
                pts = np.array([[cx-20, cy-20], [cx-20, cy+20], [cx+20, cy]], np.int32).reshape((-1,1,2))
                cv2.polylines(img, [pts], True, color, 1)
                cv2.line(imgCanvas, (cx-20, cy-20), (cx-20, cy+20), color, 2) 
                cv2.line(imgCanvas, (cx-20, cy-20), (cx+15, cy), color, 2) 
                cv2.line(imgCanvas, (cx-20, cy+20), (cx+15, cy), color, 2) 
                cv2.circle(imgCanvas, (cx+20, cy), 5, color, 2)
            
            # Draw Output Pin (VISUAL STUB)
            for pin in comp.output_pins:
                ox, oy = cx + pin[0], cy + pin[1]
                cv2.line(imgCanvas, (cx+20 if comp.type=="NOT" else cx+25, oy), (ox, oy), color, 2)
                # Output Stub Circle
                out_color = (0, 255, 0) if comp.value else (0, 0, 255)
                cv2.circle(imgCanvas, (ox, oy), 8, out_color, -1) # Output Stub

        # Blend canvas with image
        imgGray = cv2.cvtColor(imgCanvas, cv2.COLOR_BGR2GRAY)
        _, imgInv = cv2.threshold(imgGray, 50, 255, cv2.THRESH_BINARY_INV)
        imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)
        img = cv2.bitwise_and(img, imgInv)
        img = cv2.bitwise_or(img, imgCanvas)

        cv2.imshow("Logic Circuit Drawer", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
