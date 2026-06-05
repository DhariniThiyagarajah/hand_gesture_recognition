import cv2
import mediapipe as mp
from collections import Counter

def get_distance_3d_px(p1, p2, w, h):
    # Calculate 3D Euclidean distance where x, y are scaled to pixel coordinates,
    # and z (depth) is scaled similarly to x to maintain correct proportions.
    x1, y1, z1 = p1.x * w, p1.y * h, p1.z * w
    x2, y2, z2 = p2.x * w, p2.y * h, p2.z * w
    return ((x1 - x2)**2 + (y1 - y2)**2 + (z1 - z2)**2)**0.5

def get_distance_2d_px(p1, p2, w, h):
    # Calculate 2D Euclidean distance in pixels
    x1, y1 = p1.x * w, p1.y * h
    x2, y2 = p2.x * w, p2.y * h
    return ((x1 - x2)**2 + (y1 - y2)**2)**0.5

def main():
    # Initialize MediaPipe models
    mp_pose = mp.solutions.pose
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    
    # 1. Pose Model: We run this on the full frame. At 3-4 meters, the body is large 
    #    and easy to detect. This provides the exact wrist position coordinates.
    #    We use model_complexity=1 for a good balance of speed and tracking accuracy.
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # 2. Hands Model: This will run ONLY on the cropped and upscaled wrist region.
    #    Because the input is cropped and pre-zoomed, the hand takes up almost 100% 
    #    of the input frame, allowing accurate tracking even at 4 meters.
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.4,
        min_tracking_confidence=0.5
    )

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    # Configure camera to HD 1080p (or fallback to 720p automatically if 1080p is unsupported)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Temporal smoothing history for UI
    gesture_history = []
    max_history_len = 10
    display_gesture = "No Hand"

    print("--- Table Tennis Bot Gesture Identification (Pose-Guided Hands) Running ---")
    print("Press 'ESC' in the webcam window to exit.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        # Flip horizontally for natural mirror display
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # --- CASCADE STEP 1: DETECT POSE ---
        pose_results = pose.process(frame_rgb)
        
        hand_found = False
        crop_box = None
        raw_gesture_code = "[0, 0, 0, 0, 0]"
        current_gesture = "No Hand"
        tracker_state = "SEARCHING POSE"

        if pose_results.pose_landmarks:
            pose_landmarks = pose_results.pose_landmarks.landmark
            
            # Extract wrists: Left Wrist (15), Right Wrist (16)
            left_wrist = pose_landmarks[15]
            right_wrist = pose_landmarks[16]
            
            # User raises their active hand. We track the wrist that is higher on screen (smaller y)
            if right_wrist.y < left_wrist.y:
                active_wrist = right_wrist
                hand_label = "Right"
            else:
                active_wrist = left_wrist
                hand_label = "Left"

            # Check if the active wrist has decent tracking visibility
            if active_wrist.visibility > 0.5:
                # Calculate reference scale based on Shoulder-to-Shoulder distance
                # Left Shoulder: 11, Right Shoulder: 12
                p11 = pose_landmarks[11]
                p12 = pose_landmarks[12]
                shoulder_dist = get_distance_2d_px(p11, p12, w, h)
                
                # Fallback scale if shoulders aren't detected
                if shoulder_dist == 0:
                    shoulder_dist = h * 0.15
                
                # Dynamic Crop Box Size: Scale the crop square to match the body scale.
                # A crop size equal to 1.1x the shoulder distance encapsulates the hand perfectly.
                crop_size = int(shoulder_dist * 1.1)
                
                wrist_x = int(active_wrist.x * w)
                wrist_y = int(active_wrist.y * h)
                
                # Calculate boundaries of the crop box centered on the wrist
                rx_min = max(0, wrist_x - crop_size // 2)
                ry_min = max(0, wrist_y - crop_size // 2)
                rx_max = min(w, wrist_x + crop_size // 2)
                ry_max = min(h, wrist_y + crop_size // 2)
                
                crop_w = rx_max - rx_min
                crop_h = ry_max - ry_min

                # Ensure crop area is valid
                if crop_w > 40 and crop_h > 40:
                    crop_box = [rx_min, ry_min, rx_max, ry_max]
                    tracker_state = f"TRACKING WRIST ({hand_label})"
                    
                    # --- CASCADE STEP 2: CROP AND ENLARGE ---
                    crop_img = frame[ry_min:ry_max, rx_min:rx_max]
                    # Resizing: Upscale the hand crop to 384x384. This creates high-fidelity hand shapes
                    # for MediaPipe Hands, making it invariant to long distances.
                    crop_resized = cv2.resize(crop_img, (384, 384), interpolation=cv2.INTER_LINEAR)
                    crop_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)
                    
                    # Run Hand Landmark model only on the upscaled crop
                    hand_results = hands.process(crop_rgb)
                    
                    if hand_results.multi_hand_landmarks:
                        hand_found = True
                        hand_landmarks = hand_results.multi_hand_landmarks[0]
                        landmarks = hand_landmarks.landmark
                        
                        # --- CASCADE STEP 3: COORDINATE MAPPING ---
                        # Translate the relative crop landmarks back to the full-frame coordinate space
                        # so that they draw correctly on the user's full frame view.
                        for lm in landmarks:
                            lm.x = (rx_min + (lm.x * crop_w)) / w
                            lm.y = (ry_min + (lm.y * crop_h)) / h

        # --- FALLBACK STEP: DIRECT HAND DETECTION ---
        # If Pose detector failed to locate the body, try running hand detection directly on the full frame.
        if not hand_found:
            hand_results = hands.process(frame_rgb)
            if hand_results.multi_hand_landmarks:
                hand_found = True
                hand_landmarks = hand_results.multi_hand_landmarks[0]
                landmarks = hand_landmarks.landmark
                tracker_state = "DIRECT HAND"
                
                # Compute simple crop box around full-frame landmarks
                xs = [int(lm.x * w) for lm in landmarks]
                ys = [int(lm.y * h) for lm in landmarks]
                crop_box = [min(xs) - 10, min(ys) - 10, max(xs) + 10, max(ys) + 10]

        # --- STEP 3: GESTURE DETECTION & CLASSIFICATION ---
        if hand_found:
            # Draw standard landmarks on the full frame
            mp_draw.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2)
            )

            # Draw the visual tracking crop box for debugging
            if crop_box:
                cv2.rectangle(frame, (crop_box[0], crop_box[1]), (crop_box[2], crop_box[3]), (0, 255, 255), 2)

            # Scale reference is Wrist (0) to Middle finger knuckle (9)
            ref_dist = get_distance_3d_px(landmarks[0], landmarks[9], w, h)
            if ref_dist == 0:
                ref_dist = 0.01

            fingers = []

            # Thumb detection (Tip-to-Index-Knuckle distance & extension from base)
            thumb_to_index_dist = get_distance_3d_px(landmarks[4], landmarks[5], w, h)
            thumb_to_index_ratio = thumb_to_index_dist / ref_dist
            
            thumb_ext_dist = get_distance_3d_px(landmarks[2], landmarks[4], w, h)
            thumb_ext_ratio = thumb_ext_dist / ref_dist

            if thumb_to_index_ratio > 0.65 or thumb_ext_ratio > 0.55:
                fingers.append(1)  # Open
            else:
                fingers.append(0)  # Closed/Folded

            # Index, Middle, Ring, Pinky detection
            finger_tips = [8, 12, 16, 20]
            finger_mcps = [5, 9, 13, 17]
            open_thresholds = [0.55, 0.55, 0.55, 0.45]

            for i in range(4):
                dist = get_distance_3d_px(landmarks[finger_mcps[i]], landmarks[finger_tips[i]], w, h)
                ratio = dist / ref_dist
                if ratio > open_thresholds[i]:
                    fingers.append(1)
                else:
                    fingers.append(0)

            # Raw code display for HUD
            raw_gesture_code = str(fingers)

            # Gesture mapping conditions
            if fingers == [1, 1, 1, 1, 1] or fingers == [0, 1, 1, 1, 1]:
                current_gesture = "STOP LAUNCHER"
            elif fingers == [1, 0, 0, 0, 0]:
                current_gesture = "START LAUNCHER"
            elif fingers == [0, 1, 0, 0, 0]:
                current_gesture = "SOFT MODE"
            elif fingers == [0, 1, 1, 0, 0]:
                current_gesture = "FAST MODE"
            elif fingers == [0, 1, 1, 1, 0]:
                current_gesture = "SPIN MODE"
            else:
                current_gesture = "Unknown"
        else:
            current_gesture = "No Hand"

        # Temporal smoothing to prevent flickers
        gesture_history.append(current_gesture)
        if len(gesture_history) > max_history_len:
            gesture_history.pop(0)

        if gesture_history:
            most_common, count = Counter(gesture_history).most_common(1)[0]
            if count >= 6:
                display_gesture = most_common

        # --- STEP 4: HUD PANEL OVERLAY (GLASSMORPHISM EFFECT) ---
        overlay = frame.copy()
        cv2.rectangle(overlay, (20, 20), (520, 310), (15, 15, 15), cv2.FILLED)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Panel Title
        cv2.putText(frame, "Table Tennis Bot Gesture Identification", (35, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Color line indicator (Green if hand tracked, Red if searching)
        divider_color = (0, 255, 0) if hand_found else (0, 0, 255)
        cv2.line(frame, (35, 70), (500, 70), divider_color, 2)

        # Panel Details
        cv2.putText(frame, f"TRACKER STATE: {tracker_state}", (35, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100) if hand_found else (100, 100, 255), 2, cv2.LINE_AA)

        cv2.putText(frame, f"RAW GESTURE: {raw_gesture_code}", (35, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

        cv2.putText(frame, "MAPPING: 5->Stop | Thumb->Start | 1->Soft | 2->Fast | 3->Spin", (35, 165),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

        # Active Mode (large colored text)
        active_color = (255, 255, 255)
        if display_gesture == "STOP LAUNCHER":
            active_color = (0, 0, 255)     # Red
        elif display_gesture == "START LAUNCHER":
            active_color = (0, 255, 0)     # Green
        elif display_gesture in ["SOFT MODE", "FAST MODE", "SPIN MODE"]:
            active_color = (255, 165, 0)   # Orange

        cv2.putText(frame, "ACTIVE MODE:", (35, 215),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(frame, display_gesture, (35, 275),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, active_color, 4, cv2.LINE_AA)

        # Camera status in bottom right corner
        cv2.putText(frame, f"Cam resolution: {w}x{h}", (w - 240, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

        cv2.imshow("Table Tennis Bot Gesture Identification", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
