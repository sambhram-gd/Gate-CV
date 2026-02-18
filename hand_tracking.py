import cv2
import numpy as np
import os

class HandDetector:
    """Hand detector using MediaPipe Tasks API"""
    def __init__(self, mode=False, max_hands=1, detection_con=0.5, track_con=0.5):
        self.mode = mode
        self.max_hands = max_hands
        self.detection_con = detection_con
        self.track_con = track_con
        self.results = None
        self.tip_ids = [4, 8, 12, 16, 20]
        self.use_mediapipe = True
        self.detector = None
        self.frame_count = 0
        
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            
            # Model path
            model_path = os.path.join(os.path.dirname(__file__), 'hand_landmarker.task')
            if not os.path.exists(model_path):
                print(f"⚠ Model file not found at {model_path}")
                raise FileNotFoundError("hand_landmarker.task not found")
            
            # Create hand landmarker
            base_options = python.BaseOptions(model_asset_path=model_path)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=detection_con,
                min_hand_presence_confidence=detection_con,
                min_tracking_confidence=track_con
            )
            self.detector = vision.HandLandmarker.create_from_options(options)
            print("✓ MediaPipe hand tracking initialized")
            
        except Exception as e:
            print(f"⚠ MediaPipe initialization failed: {e}")
            self.use_mediapipe = False

    def find_hands(self, img, draw=True):
        if not self.use_mediapipe or not self.detector:
            return img
            
        try:
            import mediapipe as mp
            
            # Convert to RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            
            # Detect
            self.frame_count += 1
            detection_result = self.detector.detect_for_video(mp_image, self.frame_count)
            self.results = detection_result
            
            # Draw if requested
            if draw and detection_result.hand_landmarks:
                for hand_landmarks in detection_result.hand_landmarks:
                    # Draw each landmark
                    h, w, c = img.shape
                    for landmark in hand_landmarks:
                        cx, cy = int(landmark.x * w), int(landmark.y * h)
                        cv2.circle(img, (cx, cy), 3, (0, 255, 0), -1)
                    
                    # Draw connections
                    connections = [
                        (0,1), (1,2), (2,3), (3,4),  # Thumb
                        (0,5), (5,6), (6,7), (7,8),  # Index
                        (0,9), (9,10), (10,11), (11,12),  # Middle
                        (0,13), (13,14), (14,15), (15,16),  # Ring
                        (0,17), (17,18), (18,19), (19,20),  # Pinky
                        (5,9), (9,13), (13,17)  # Palm
                    ]
                    for connection in connections:
                        start_idx, end_idx = connection
                        if start_idx < len(hand_landmarks) and end_idx < len(hand_landmarks):
                            start = hand_landmarks[start_idx]
                            end = hand_landmarks[end_idx]
                            start_point = (int(start.x * w), int(start.y * h))
                            end_point = (int(end.x * w), int(end.y * h))
                            cv2.line(img, start_point, end_point, (0, 255, 0), 2)
                            
        except Exception as e:
            print(f"Error in find_hands: {e}")
            
        return img

    def find_position(self, img, hand_no=0, draw=True):
        lm_list = []
        if not self.use_mediapipe or not self.results:
            return lm_list
            
        if self.results.hand_landmarks and hand_no < len(self.results.hand_landmarks):
            my_hand = self.results.hand_landmarks[hand_no]
            h, w, c = img.shape
            for id, lm in enumerate(my_hand):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append([id, cx, cy])
                if draw:
                    cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
        return lm_list

    def fingers_up(self, lm_list):
        fingers = []
        if len(lm_list) == 0:
            return fingers
            
        # Thumb
        if lm_list[self.tip_ids[0]][1] > lm_list[self.tip_ids[0] - 1][1]:
            fingers.append(1)
        else:
            fingers.append(0)

        # 4 Fingers
        for id in range(1, 5):
            if lm_list[self.tip_ids[id]][2] < lm_list[self.tip_ids[id] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)
        return fingers
