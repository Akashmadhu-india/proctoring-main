import cv2
import mediapipe as mp
import head_pose
import object_detection
import audio # Import audio to access AUDIO_CHEAT
import numpy as np
import math

# Global variables for cheat detection
EYE_CHEAT = 0
BLINK_CHEAT = 0

# Constants for eye tracking
EAR_THRESHOLD = 0.2  # Eye Aspect Ratio threshold for blink detection
CONSECUTIVE_FRAMES_THRESHOLD = 5  # Number of consecutive frames for a blink to be registered
GAZE_THRESHOLD = 0.3  # Reduced threshold for detecting horizontal (left/right) gaze to decrease sensitivity
VERTICAL_GAZE_THRESHOLD = 0.2 # Reduced threshold for detecting vertical (up/down) gaze to decrease sensitivity. Looking up is > 1-thresh, down is < thresh.

# Landmark indices from MediaPipe
LEFT_EYE_LANDMARKS = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE_LANDMARKS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_IRIS_LANDMARKS = [474, 475, 476, 477]
RIGHT_IRIS_LANDMARKS = [469, 470, 471, 472]

def euclidean_distance(p1, p2):
    """Calculate Euclidean distance between two points."""
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def get_ear(landmarks, eye_indices):
    """Calculate the Eye Aspect Ratio (EAR) for a single eye."""
    try:
        # Vertical landmarks
        p2 = landmarks[eye_indices[11]] # Top
        p6 = landmarks[eye_indices[3]]  # Bottom
        p3 = landmarks[eye_indices[12]] # Top
        p5 = landmarks[eye_indices[4]]  # Bottom

        # Horizontal landmarks
        p1 = landmarks[eye_indices[0]]  # Left corner
        p4 = landmarks[eye_indices[8]]  # Right corner

        ver_dist1 = euclidean_distance((p2.x, p2.y), (p6.x, p6.y))
        ver_dist2 = euclidean_distance((p3.x, p3.y), (p5.x, p5.y))
        hor_dist = euclidean_distance((p1.x, p1.y), (p4.x, p4.y))

        return (ver_dist1 + ver_dist2) / (2.0 * hor_dist)
    except:
        return 0.0

def get_gaze_ratio(landmarks, eye_indices, iris_indices, img_w, img_h):
    """Calculate the gaze ratio to determine horizontal eye movement."""
    try:
        eye_region = np.array([(landmarks[i].x * img_w, landmarks[i].y * img_h) for i in eye_indices])
        
        # Get corners of the eye
        eye_left_corner = (landmarks[eye_indices[0]].x * img_w, landmarks[eye_indices[0]].y * img_h)
        eye_right_corner = (landmarks[eye_indices[8]].x * img_w, landmarks[eye_indices[8]].y * img_h)
        eye_width = euclidean_distance(eye_left_corner, eye_right_corner)

        # Get center of the iris
        iris_center_x = sum([landmarks[i].x for i in iris_indices]) / len(iris_indices) * img_w
        
        # Calculate gaze ratio
        gaze_ratio = (iris_center_x - eye_left_corner[0]) / eye_width
        return gaze_ratio
    except:
        return 0.5 # Return center if something fails

def get_vertical_gaze_ratio(landmarks, eye_indices, iris_indices, img_w, img_h):
    """Calculate the vertical gaze ratio to determine up/down eye movement."""
    try:
        # Get top and bottom of the eye
        eye_top = (landmarks[eye_indices[11]].x * img_w, landmarks[eye_indices[11]].y * img_h)
        eye_bottom = (landmarks[eye_indices[3]].x * img_w, landmarks[eye_indices[3]].y * img_h)
        eye_height = euclidean_distance(eye_top, eye_bottom)

        if eye_height == 0: return 0.5

        # Get center of the iris
        iris_center_y = sum([landmarks[i].y for i in iris_indices]) / len(iris_indices) * img_h

        # Calculate gaze ratio
        vertical_gaze_ratio = (iris_center_y - eye_top[1]) / eye_height
        return vertical_gaze_ratio
    except:
        return 0.5 # Return center if something fails

def track_eyes(detection_module):
    """
    Main function to track eyes using webcam feed.
    Detects blinks and horizontal gaze direction.
    """
    # Use the passed-in detection module to avoid circular imports
    global EYE_CHEAT, BLINK_CHEAT
    
    blink_counter = 0
    frame_counter = 0
    OBJECT_DETECTION_INTERVAL = 10 # Run object detection every 10 frames

    cap = cv2.VideoCapture(0)
    mp_face_mesh = mp.solutions.face_mesh

    with mp_face_mesh.FaceMesh(
        max_num_faces=2, # Allow detection of more than one face
        refine_landmarks=True, # Enable iris tracking
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                continue

            image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = face_mesh.process(image)
            
            # Call head pose estimation
            head_pose_image = head_pose.pose(image)

            frame_counter += 1
            if frame_counter % OBJECT_DETECTION_INTERVAL == 0:
                # Call object detection periodically
                final_image = object_detection.detect_objects(head_pose_image)
            else:
                # For intermediate frames, just use the image from head pose
                final_image = head_pose_image

            if results.multi_face_landmarks: # This check is now redundant but safe
                img_h, img_w, _ = image.shape
                landmarks = results.multi_face_landmarks[0].landmark

                # --- Blink Detection ---
                left_ear = get_ear(landmarks, LEFT_EYE_LANDMARKS)
                right_ear = get_ear(landmarks, RIGHT_EYE_LANDMARKS)
                avg_ear = (left_ear + right_ear) / 2.0

                if avg_ear < EAR_THRESHOLD:
                    blink_counter += 1
                else:
                    if blink_counter >= CONSECUTIVE_FRAMES_THRESHOLD:
                        BLINK_CHEAT = 1 # Set cheat flag for long blink
                    else:
                        BLINK_CHEAT = 0 # Reset if eyes are open
                    blink_counter = 0

                # --- Gaze Detection ---
                left_gaze_ratio = get_gaze_ratio(landmarks, LEFT_EYE_LANDMARKS, LEFT_IRIS_LANDMARKS, img_w, img_h)
                right_gaze_ratio = get_gaze_ratio(landmarks, RIGHT_EYE_LANDMARKS, RIGHT_IRIS_LANDMARKS, img_w, img_h)
                avg_gaze_ratio = (left_gaze_ratio + right_gaze_ratio) / 2.0

                left_vertical_gaze = get_vertical_gaze_ratio(landmarks, LEFT_EYE_LANDMARKS, LEFT_IRIS_LANDMARKS, img_w, img_h)
                right_vertical_gaze = get_vertical_gaze_ratio(landmarks, RIGHT_EYE_LANDMARKS, RIGHT_IRIS_LANDMARKS, img_w, img_h)
                avg_vertical_gaze = (left_vertical_gaze + right_vertical_gaze) / 2.0

                # Check for horizontal or vertical gaze deviation
                if avg_gaze_ratio > 1 - GAZE_THRESHOLD or avg_gaze_ratio < GAZE_THRESHOLD:
                    EYE_CHEAT = 1 # Looking Left or Right
                elif avg_vertical_gaze > 1 - VERTICAL_GAZE_THRESHOLD or avg_vertical_gaze < VERTICAL_GAZE_THRESHOLD:
                    EYE_CHEAT = 1 # Looking Up or Down
                else:
                    EYE_CHEAT = 0 # Looking Center

            # --- Display Cheat Probability Bar ---
            img_h, img_w, _ = final_image.shape
            bar_width = int(img_w * 0.8)
            bar_start_x = int((img_w - bar_width) / 2)
            
            # Clamp cheat percentage between 0 and 1
            cheat_percent = max(0, min(1, detection_module.PERCENTAGE_CHEAT))

            # Draw background of the bar
            cv2.rectangle(final_image, (bar_start_x, img_h - 40), (bar_start_x + bar_width, img_h - 20), (255, 255, 255), -1)
            # Draw foreground of the bar based on cheat percentage
            fill_width = int(bar_width * cheat_percent)
            cv2.rectangle(final_image, (bar_start_x, img_h - 40), (bar_start_x + fill_width, img_h - 20), (0, 0, 255), -1)
            # Add text label
            text = f"Suspicion Level: {cheat_percent:.0%}"
            cv2.putText(final_image, text, (bar_start_x, img_h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # --- Display Status of Individual Cheat Flags ---
            active_cheats = []
            if head_pose.X_AXIS_CHEAT == 1 or head_pose.Y_AXIS_CHEAT == 1:
                active_cheats.append("Looking Away")
            if EYE_CHEAT == 1:
                active_cheats.append("Eye Gaze Off-Center")
            if head_pose.MULTIPLE_FACES_CHEAT == 1:
                active_cheats.append("Multiple Faces Detected")
            if object_detection.OBJECT_CHEAT == 1:
                active_cheats.append("Prohibited Object Detected")
            if audio.AUDIO_CHEAT == 1:
                active_cheats.append("Speaking Detected")
            # if head_pose.MOUTH_CHEAT == 1 and audio.AUDIO_CHEAT == 0:
            #     active_cheats.append("Silent Whispering")
            if BLINK_CHEAT == 1:
                active_cheats.append("Eyes Closed For Too Long")

            # Display active cheat statuses
            y_pos = 30
            for cheat_text in active_cheats:
                cv2.putText(final_image, f"ALERT: {cheat_text}", (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                y_pos += 30

            cv2.imshow('Proctoring Feed', final_image)
            if cv2.waitKey(5) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    pass # This module is not meant to be run directly