import cv2
import numpy as np

class ShapeClassifier:
    def __init__(self):
        pass

    def classify(self, stroke_points):
        """
        Classifies a list of points (a stroke) into a shape type.
        Returns: 'line', 'triangle', 'rectangle', 'circle', or 'unknown'
        """
        if len(stroke_points) < 5:
            return 'unknown'

        # Convert to numpy array of shape (N, 1, 2) which OpenCV expects for contours
        contours = np.array(stroke_points, dtype=np.int32).reshape((-1, 1, 2))
        
        # Approximate the polygon
        epsilon = 0.04 * cv2.arcLength(contours, True) # True means assuming closed for arcLength, but maybe not?
        # Actually for approxPolyDP boolean closed arg:
        # If we want to detect if it's closed or open, we should check distance between start and end.
        
        start_pt = stroke_points[0]
        end_pt = stroke_points[-1]
        dist = np.hypot(start_pt[0] - end_pt[0], start_pt[1] - end_pt[1])
        
        is_closed = dist < 50 # Heuristic: if start and end are close, it's a closed shape
        
        approx = cv2.approxPolyDP(contours, epsilon, is_closed)
        num_vertices = len(approx)

        if not is_closed:
            return 'line'
        
        if num_vertices == 3:
            return 'triangle' # NOT Gate
        elif num_vertices == 4:
            return 'rectangle' # AND Gate or OR Gate (differentiate later)
        elif num_vertices > 4:
             return 'circle' # Input/Output Node
        
        return 'unknown'
