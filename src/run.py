import audio
import detection
import eye_gaze
import threading as th

if __name__ == "__main__":
    # Start the background threads for video and audio processing
    # Set them as daemon threads so they exit when the main program (the graph) closes
    eye_gaze_thread = th.Thread(target=eye_gaze.track_eyes, args=(detection,), daemon=True)
    audio_thread = th.Thread(target=audio.sound, daemon=True)

    eye_gaze_thread.start()
    audio_thread.start()

    # Run the detection and graphing in the main thread
    # This will block until the graph window is closed
    detection.run_detection()
