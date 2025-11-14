import time
import audio
from datetime import datetime
import head_pose
import matplotlib.pyplot as plt
import eye_gaze
import object_detection
import numpy as np

# place holders 
GLOBAL_CHEAT = 0
PERCENTAGE_CHEAT = 0
CHEAT_THRESH = 0.6

# --- Matplotlib Setup ---
PLOT_LENGTH = 200
XDATA = list(range(PLOT_LENGTH))
YDATA = [0] * PLOT_LENGTH

# State tracking to log events only once
last_log_time = {}
LOG_COOLDOWN = 5 # seconds

def log_event(event_type, message):
    """Logs a cheating event to a file with a timestamp, respecting a cooldown."""
    current_time = time.time()
    if event_type not in last_log_time or current_time - last_log_time[event_type] > LOG_COOLDOWN:
        with open("proctoring_log.txt", "a") as f:
            f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - ALERT: {message}\n")
        last_log_time[event_type] = current_time

def avg(current, previous):
    """
    Calculates the Exponential Moving Average (EMA) to smooth the cheat score.
    This provides a more stable and predictable score over time.
    """
    # Alpha is the smoothing factor. A higher alpha makes the average more
    # responsive to recent changes.
    if current > previous: # When cheat score is increasing, be more responsive.
        # When cheat score is increasing, be more responsive.
        alpha = 0.1
    else:
        # When cheat score is decreasing, decay more slowly.
        alpha = 0.01
    return alpha * current + (1 - alpha) * previous
def process():
    global GLOBAL_CHEAT, PERCENTAGE_CHEAT, CHEAT_THRESH
    
    # Weights for different cheat detections
    head_x_weight = 0.2
    head_y_weight = 0.3
    audio_weight = 0.3
    eye_gaze_weight = 0.4 # Higher weight for eye movement
    object_cheat_weight = 0.5 # Highest weight for detecting prohibited objects
    silent_mouth_weight = 0.45 # High weight for silent mouth movement (whispering)
    multiple_faces_weight = 0.9 # Very high weight for multiple faces
    eye_blink_weight = 0.2

    # Initialize cheat score for this frame
    current_cheat_score = 0

    # # Detect silent mouth movement (whispering) - DISABLED as per request
    # if head_pose.MOUTH_CHEAT == 1 and audio.AUDIO_CHEAT == 0:
    #     log_event("silent_mouth", "Silent whispering detected.")
    #     current_cheat_score += silent_mouth_weight

    # Add other weighted cheat flags
    if head_pose.X_AXIS_CHEAT == 1 or head_pose.Y_AXIS_CHEAT == 1:
        log_event("looking_away", "User looked away from the screen.")
        current_cheat_score += max(head_pose.X_AXIS_CHEAT * head_x_weight, head_pose.Y_AXIS_CHEAT * head_y_weight)
    if audio.AUDIO_CHEAT == 1:
        log_event("speaking", "Speaking or noise detected.")
        current_cheat_score += audio_weight
    if object_detection.OBJECT_CHEAT == 1:
        log_event("object_detected", "Prohibited object detected.")
        current_cheat_score += object_cheat_weight
    if eye_gaze.EYE_CHEAT == 1:
        log_event("gaze_off_center", "Eye gaze is off-center.")
        current_cheat_score += eye_gaze_weight
    if eye_gaze.BLINK_CHEAT == 1:
        log_event("long_blink", "Eyes were closed for an extended period.")
        current_cheat_score += eye_blink_weight
    if head_pose.MULTIPLE_FACES_CHEAT == 1:
        log_event("multiple_faces", "Multiple faces detected in the frame.")
        current_cheat_score += multiple_faces_weight
    
    # Reset all cheat flags after processing to ensure they are captured in the next cycle
    # These flags are managed by their respective modules, so we reset them here
    # to ensure they are captured just once per event.
    eye_gaze.BLINK_CHEAT = 0
    head_pose.MOUTH_CHEAT = 0
    head_pose.X_AXIS_CHEAT = 0
    head_pose.Y_AXIS_CHEAT = 0

    # NOTE: MULTIPLE_FACES_CHEAT is reset within head_pose.py in each frame, so no reset is needed here.


    PERCENTAGE_CHEAT = avg(current_cheat_score, PERCENTAGE_CHEAT)

    if PERCENTAGE_CHEAT > CHEAT_THRESH:
        GLOBAL_CHEAT = 1
        print("CHEATING")
    else:
        GLOBAL_CHEAT = 0
    print("Cheat percent: ", PERCENTAGE_CHEAT, GLOBAL_CHEAT)

def run_detection():
    """Continuously processes cheat flags and displays the real-time graph."""
    global XDATA, YDATA

    # --- Setup the real-time plot ---
    plt.ion() # Enable interactive mode
    fig = plt.figure()

    axes = plt.gca()
    axes.set_xlim(0, PLOT_LENGTH)
    axes.set_ylim(0, 1)
    line, = axes.plot(XDATA, YDATA, 'r-')
    plt.title("Suspicion Level Over Time")
    plt.xlabel("Time")
    plt.ylabel("Cheat Probability")
    plt.show(block=False) # Show the plot without blocking

    while True:
        process() # Update the cheat score
        YDATA.pop(0)
        YDATA.append(PERCENTAGE_CHEAT)
        line.set_ydata(YDATA)
        plt.draw()
        plt.pause(1e-17)
        time.sleep(1/5) # A small delay to allow GUI to update
