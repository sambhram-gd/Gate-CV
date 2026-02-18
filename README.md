# Logic Circuit Drawer with Hand Gestures

Draw logic circuits in the air using your hand! This project uses computer vision to detect hand gestures and lets you create working logic gate circuits.

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install opencv-python mediapipe numpy
   ```

2. **Run the application:**
   ```bash
   python main.py
   ```

3. **Press 'q' to quit**

## How to Use

### Gestures

1. **Drawing Mode** 
   - Raise only your **index finger** (pointer finger up, all others down)
   - Move your hand to draw
   - You'll see "Drawing Mode" text at the top

2. **Hover/Selection Mode**
   - Raise **index AND middle fingers** together (peace sign ✌️)
   - This stops drawing and lets you reposition
   - When you enter hover mode after drawing, the shape is recognized
   - You'll see "Hover Mode" text

3. **Toggle Input** 
   - While in hover mode, move near a component
   - **Pinch** (bring thumb and index finger together)
   - Input components will toggle between 0 and 1

### Shapes = Components

| What to Draw | What You Get | How to Draw It |
|--------------|--------------|----------------|
| Rectangle | AND Gate | Draw a closed box shape |
| Triangle | NOT Gate | Draw 3 corners and close |
| Circle | OR Gate / Input | Draw a round closed shape |
| Line | Wire | Draw a straight or curved line |

### Visual Feedback

- **Red** = Logic LOW (0)
- **Green** = Logic HIGH (1)
- Components without inputs are treated as inputs you can toggle

## Troubleshooting

### "No Hand Detected" 
- Make sure your hand is clearly visible to the camera
- Try better lighting
- Keep your hand in frame and not too close/far
- MediaPipe works best with contrasting backgrounds

### Recognition Issues
- **Draw shapes clearly** - close the loops for circles/rectangles/triangles
- **Lift finger to confirm** - switch to hover mode (2 fingers) after drawing
- **Draw deliberately** - not too fast or jittery

### Application won't start
- `pip install --upgrade opencv-python mediapipe numpy`
- Make sure your webcam is not being used by another application

## Project Structure

```
gate_cv/
├── main.py                 # Main application loop
├── hand_tracking.py        # MediaPipe hand detection wrapper
├── shape_recognition.py    # Shape classification logic
└── circuit.py             # Logic simulation engine
```

## Tips

- Start simple: Draw one AND gate (rectangle), then draw a circle as an input
- Connect them with a line (wire)
- Pinch near the circle input to toggle it
- Watch the wire and gate change color!

Enjoy building circuits in the air! ⚡✋
