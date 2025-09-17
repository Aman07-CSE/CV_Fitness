import cv2
import mediapipe as mp
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from threading import Thread
import numpy as np
from PIL import Image, ImageTk
import sys

# --------------------- Kalman Filter ---------------------
class KalmanFilter1D:
    def __init__(self):
        self.state = np.zeros(2)
        self.P = np.eye(2) * 1000
        self.F = np.array([[1, 1], [0, 1]])
        self.H = np.array([[1, 0]])
        self.R = np.array([[5]])
        self.Q = np.eye(2)

    def predict(self):
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        z = float(np.asarray(z).mean())  # Ensure scalar
        y = z - (self.H @ self.state)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.state = self.state + K.flatten() * y
        self.P = self.P - K @ self.H @ self.P

    def get_state(self):
        return float(self.state[0])

# --------------------- Exercise Tracker ---------------------
class ExerciseTracker:
    def __init__(self):
        self.left_reps = self.right_reps = 0
        self.pushup_reps = self.squat_reps = 0
        self.chest_fly_reps = 0

        self.left_state = self.right_state = "down"
        self.pushup_state = self.squat_state = "up"
        self.chest_fly_state = "close"

        self.kalman_filter = KalmanFilter1D()

    # --- Helper Methods ---
    @staticmethod
    def calculate_angle(a, b, c):
        a, b, c = np.array(a), np.array(b), np.array(c)
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians * 180.0 / np.pi)
        return 360 - angle if angle > 180 else angle

    @staticmethod
    def calculate_horizontal_distance(a, b):
        a, b = np.asarray(a), np.asarray(b)
        return float(np.abs(a[0] - b[0]))

    # --- Counting Methods ---
    def count_reps(self, angle, rep_count, state, down_threshold=160, up_threshold=70, tol=5):
        if angle > down_threshold - tol and state == "up":
            state = "down"
        elif angle < up_threshold + tol and state == "down":
            rep_count += 1
            state = "up"
        return rep_count, state

    def count_pushups(self, left_angle, right_angle, threshold_down=90, threshold_up=160):
        if left_angle < threshold_down and right_angle < threshold_down and self.pushup_state == "up":
            self.pushup_state = "down"
        elif left_angle > threshold_up and right_angle > threshold_up and self.pushup_state == "down":
            self.pushup_reps += 1
            self.pushup_state = "up"

    def count_squats(self, knee_angle, threshold_down=90, threshold_up=160):
        if knee_angle < threshold_down and self.squat_state == "up":
            self.squat_state = "down"
        elif knee_angle > threshold_up and self.squat_state == "down":
            self.squat_reps += 1
            self.squat_state = "up"

    def count_chest_fly(self, distance, min_threshold=100, max_threshold=250, tol=5):
        distance = float(np.asarray(distance).mean())  # Ensure scalar
        self.kalman_filter.predict()
        self.kalman_filter.update(distance)
        smoothed_distance = self.kalman_filter.get_state()

        if self.chest_fly_state == "close" and smoothed_distance > max_threshold - tol:
            self.chest_fly_state = "open"
        elif self.chest_fly_state == "open" and smoothed_distance < min_threshold + tol:
            if smoothed_distance < (min_threshold + tol) * 0.9:
                self.chest_fly_reps += 1
                self.chest_fly_state = "close"

# --------------------- Fitness Application ---------------------
class FitnessApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Fitness Tracking System")
        self.root.geometry("900x700")
        self.root.configure(bg="#40E0D0")

        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(static_image_mode=False,
                                      min_detection_confidence=0.5,
                                      min_tracking_confidence=0.5)

        self.tracker = ExerciseTracker()
        self.video_path = None
        self.stop_tracking = False
        self.log_window = None
        self.log_text_widget = None
        self.img_tk = None  # persistent reference to image

        self.setup_gui()
        self.root.after(100, self.load_video_on_start)
        self.root.mainloop()

    # --------------------- GUI ---------------------
    def setup_gui(self):
        style = ttk.Style()
        style.configure("TButton", font=("Helvetica", 12, "bold"), foreground="#000000", padding=5)

        tk.Label(self.root, text="Human Fitness Tracking and Counting System",
                 font=("Helvetica", 20, "bold")).pack(pady=10)

        self.canvas = tk.Canvas(self.root, width=800, height=450, bg="#dcdcdc")
        self.canvas.pack(pady=10)

        self.info_label = tk.Label(self.root, text="", font=("Helvetica", 12), bg="#f0f8ff",
                                   justify=tk.LEFT, anchor="w")
        self.info_label.pack(pady=10, fill=tk.BOTH, padx=10)

        button_frame = tk.Frame(self.root, bg="#f0f8ff")
        button_frame.pack(pady=10)

        ttk.Button(button_frame, text="Choose Video File", command=self.load_video).grid(row=0, column=0, padx=5)
        ttk.Button(button_frame, text="Start Tracking",
                   command=lambda: Thread(target=self.start_tracking).start()).grid(row=0, column=1, padx=5)
        ttk.Button(button_frame, text="Stop Tracking", command=self.stop_tracking_process).grid(row=0, column=2, padx=5)
        ttk.Button(button_frame, text="View Logs", command=self.open_log_window).grid(row=0, column=3, padx=5)
        ttk.Button(button_frame, text="Exit", command=self.stop_monitoring).grid(row=0, column=4, padx=5)

    # --------------------- Logging ---------------------
    def open_log_window(self):
        if self.log_window is None or not tk.Toplevel.winfo_exists(self.log_window):
            self.log_window = tk.Toplevel()
            self.log_window.title("Log Window")
            self.log_window.geometry("600x400")
            self.log_text_widget = tk.Text(self.log_window, wrap="word", font=("Helvetica", 10))
            self.log_text_widget.pack(expand=True, fill=tk.BOTH)

    def log_message(self, message):
        if self.log_text_widget:
            self.log_text_widget.after(0, lambda: self._update_log_widget(message))
        print(message)

    def _update_log_widget(self, message):
        self.log_text_widget.insert(tk.END, message + "\n")
        self.log_text_widget.see(tk.END)

    # --------------------- Video Handling ---------------------
    def load_video(self):
        self.video_path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4;*.avi")])
        if self.video_path:
            messagebox.showinfo("Video Selected", f"Selected Video: {self.video_path}")
            self.log_message(f"Video selected: {self.video_path}")

    def load_video_on_start(self):
        self.load_video()

    def stop_tracking_process(self):
        self.stop_tracking = True
        self.log_message("Tracking stopped by user.")

    def stop_monitoring(self):
        self.stop_tracking = True
        self.root.quit()
        sys.exit(0)

    # --------------------- Canvas ---------------------
    def update_canvas(self, frame):
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.img_tk = ImageTk.PhotoImage(Image.fromarray(img_rgb))
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.img_tk)

    # --------------------- Tracking ---------------------
    def start_tracking(self):
        if not self.video_path:
            messagebox.showerror("Error", "Please select a video file first!")
            return

        cap = cv2.VideoCapture(self.video_path)
        self.stop_tracking = False
        self.log_message("Tracking started.")

        while not self.stop_tracking:
            ret, frame = cap.read()
            if not ret:
                self.log_message("End of video or error reading frame.")
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (800, 450))
            h, w, _ = frame.shape

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_frame)
            if results.pose_landmarks:
                self.mp_draw.draw_landmarks(frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)
                landmarks = results.pose_landmarks.landmark

                def get_landmark(idx):
                    lm = landmarks[idx]
                    return [lm.x * w, lm.y * h]

                left_shoulder = get_landmark(self.mp_pose.PoseLandmark.LEFT_SHOULDER.value)
                right_shoulder = get_landmark(self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value)
                left_elbow = get_landmark(self.mp_pose.PoseLandmark.LEFT_ELBOW.value)
                right_elbow = get_landmark(self.mp_pose.PoseLandmark.RIGHT_ELBOW.value)
                left_wrist = get_landmark(self.mp_pose.PoseLandmark.LEFT_WRIST.value)
                right_wrist = get_landmark(self.mp_pose.PoseLandmark.RIGHT_WRIST.value)
                left_hip = get_landmark(self.mp_pose.PoseLandmark.LEFT_HIP.value)
                left_knee = get_landmark(self.mp_pose.PoseLandmark.LEFT_KNEE.value)
                left_ankle = get_landmark(self.mp_pose.PoseLandmark.LEFT_ANKLE.value)

                left_elbow_angle = self.tracker.calculate_angle(left_shoulder, left_elbow, left_wrist)
                right_elbow_angle = self.tracker.calculate_angle(right_shoulder, right_elbow, right_wrist)
                left_knee_angle = self.tracker.calculate_angle(left_hip, left_knee, left_ankle)
                chest_distance = self.tracker.calculate_horizontal_distance(left_wrist, right_wrist)

                # Update counters
                self.tracker.left_reps, self.tracker.left_state = self.tracker.count_reps(
                    left_elbow_angle, self.tracker.left_reps, self.tracker.left_state)
                self.tracker.right_reps, self.tracker.right_state = self.tracker.count_reps(
                    right_elbow_angle, self.tracker.right_reps, self.tracker.right_state)
                self.tracker.count_pushups(left_elbow_angle, right_elbow_angle)
                self.tracker.count_squats(left_knee_angle)
                self.tracker.count_chest_fly(chest_distance)

                # Overlay counts
                cv2.putText(frame, f'Dumbbell Left: {self.tracker.left_reps}', (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(frame, f'Dumbbell Right: {self.tracker.right_reps}', (20, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(frame, f'Push-ups: {self.tracker.pushup_reps}', (20, 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f'Squats: {self.tracker.squat_reps}', (20, 170),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                cv2.putText(frame, f'Chest Fly: {self.tracker.chest_fly_reps}', (20, 210),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            self.update_canvas(frame)
            self.root.update_idletasks()
            self.root.update()

        cap.release()
        self.log_message("Tracking stopped.")

# --------------------- Run App ---------------------
if __name__ == "__main__":
    FitnessApp()
import cv2
import mediapipe as mp
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from threading import Thread
import numpy as np
from PIL import Image, ImageTk
import sys
import time

# --------------------- Kalman Filter ---------------------
class KalmanFilter1D:
    def __init__(self):
        # 1D measurement, 2D state: [value, velocity]
        self.state = np.zeros(2)
        self.P = np.eye(2) * 1000.0
        self.F = np.array([[1.0, 1.0], [0.0, 1.0]])
        self.H = np.array([[1.0, 0.0]])
        self.R = np.array([[5.0]])
        self.Q = np.eye(2) * 0.01

    def predict(self):
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        # Accept scalars or arrays; collapse to scalar measurement
        z = float(np.asarray(z).mean())
        y = z - (self.H @ self.state)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        # Update state and covariance
        self.state = self.state + (K.flatten() * float(y))
        I = np.eye(self.P.shape[0])
        self.P = (I - K @ self.H) @ self.P

    def get_state(self):
        return float(self.state[0])


# --------------------- Exercise Tracker ---------------------
class ExerciseTracker:
    def __init__(self):
        self.left_reps = 0
        self.right_reps = 0
        self.pushup_reps = 0
        self.squat_reps = 0
        self.chest_fly_reps = 0

        self.left_state = "down"
        self.right_state = "down"
        self.pushup_state = "up"
        self.squat_state = "up"
        self.chest_fly_state = "close"

        self.kalman_filter = KalmanFilter1D()

    # --- Helper Methods ---
    @staticmethod
    def calculate_angle(a, b, c):
        a, b, c = np.array(a), np.array(b), np.array(c)
        radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
        angle = np.abs(radians * 180.0 / np.pi)
        return 360.0 - angle if angle > 180.0 else angle

    @staticmethod
    def calculate_horizontal_distance(a, b):
        a, b = np.asarray(a), np.asarray(b)
        return float(np.abs(a[0] - b[0]))

    # --- Counting Methods ---
    def count_reps(self, angle, rep_count, state, down_threshold=160, up_threshold=70, tol=5):
        # Simple up/down state machine for single-joint reps
        if angle > (down_threshold - tol) and state == "up":
            state = "down"
        elif angle < (up_threshold + tol) and state == "down":
            rep_count += 1
            state = "up"
        return rep_count, state

    def count_pushups(self, left_angle, right_angle, threshold_down=90, threshold_up=160):
        if left_angle < threshold_down and right_angle < threshold_down and self.pushup_state == "up":
            self.pushup_state = "down"
        elif left_angle > threshold_up and right_angle > threshold_up and self.pushup_state == "down":
            self.pushup_reps += 1
            self.pushup_state = "up"

    def count_squats(self, knee_angle, threshold_down=90, threshold_up=160):
        if knee_angle < threshold_down and self.squat_state == "up":
            self.squat_state = "down"
        elif knee_angle > threshold_up and self.squat_state == "down":
            self.squat_reps += 1
            self.squat_state = "up"

    def count_chest_fly(self, distance, min_threshold=100, max_threshold=250, tol=5):
        # distance can be scalar or array-like
        distance = float(np.asarray(distance).mean())
        self.kalman_filter.predict()
        self.kalman_filter.update(distance)
        smoothed_distance = self.kalman_filter.get_state()

        if self.chest_fly_state == "close" and smoothed_distance > (max_threshold - tol):
            self.chest_fly_state = "open"
        elif self.chest_fly_state == "open" and smoothed_distance < (min_threshold + tol):
            # additional small margin check to avoid false triggers
            if smoothed_distance < (min_threshold + tol) * 0.95:
                self.chest_fly_reps += 1
                self.chest_fly_state = "close"


# --------------------- Fitness Application ---------------------
class FitnessApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Fitness Tracking System")
        self.root.geometry("900x700")
        self.root.configure(bg="#40E0D0")

        # MediaPipe
        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(static_image_mode=False,
                                      min_detection_confidence=0.5,
                                      min_tracking_confidence=0.5)

        # Tracker
        self.tracker = ExerciseTracker()
        self.video_path = None
        self.stop_tracking = False
        self.log_window = None
        self.log_text_widget = None
        self.img_tk = None  # persistent reference to image
        self.canvas_image_id = None

        self.setup_gui()
        # handle window close
        self.root.protocol("WM_DELETE_WINDOW", self.stop_monitoring)
        # optional: open file dialog at startup
        self.root.after(100, self.load_video_on_start)
        self.root.mainloop()

    # --------------------- GUI ---------------------
    def setup_gui(self):
        style = ttk.Style()
        style.configure("TButton", font=("Helvetica", 12, "bold"), foreground="#000000", padding=5)

        tk.Label(self.root, text="Human Fitness Tracking and Counting System",
                 font=("Helvetica", 20, "bold"), bg="#40E0D0").pack(pady=10)

        self.canvas = tk.Canvas(self.root, width=800, height=450, bg="#dcdcdc")
        self.canvas.pack(pady=10)

        self.info_label = tk.Label(self.root, text="", font=("Helvetica", 12), bg="#f0f8ff",
                                   justify=tk.LEFT, anchor="w")
        self.info_label.pack(pady=10, fill=tk.BOTH, padx=10)

        button_frame = tk.Frame(self.root, bg="#f0f8ff")
        button_frame.pack(pady=10)

        ttk.Button(button_frame, text="Choose Video File", command=self.load_video).grid(row=0, column=0, padx=5)
        ttk.Button(button_frame, text="Start Tracking",
                   command=lambda: Thread(target=self.start_tracking, daemon=True).start()).grid(row=0, column=1, padx=5)
        ttk.Button(button_frame, text="Stop Tracking", command=self.stop_tracking_process).grid(row=0, column=2, padx=5)
        ttk.Button(button_frame, text="View Logs", command=self.open_log_window).grid(row=0, column=3, padx=5)
        ttk.Button(button_frame, text="Exit", command=self.stop_monitoring).grid(row=0, column=4, padx=5)

    # --------------------- Logging ---------------------
    def open_log_window(self):
        if self.log_window is None or not tk.Toplevel.winfo_exists(self.log_window):
            self.log_window = tk.Toplevel()
            self.log_window.title("Log Window")
            self.log_window.geometry("600x400")
            self.log_text_widget = tk.Text(self.log_window, wrap="word", font=("Helvetica", 10))
            self.log_text_widget.pack(expand=True, fill=tk.BOTH)

    def log_message(self, message):
        if self.log_text_widget:
            self.log_text_widget.after(0, lambda: self._update_log_widget(message))
        print(message)

    def _update_log_widget(self, message):
        if self.log_text_widget:
            self.log_text_widget.insert(tk.END, message + "\n")
            self.log_text_widget.see(tk.END)

    # --------------------- Video Handling ---------------------
    def load_video(self):
        self.video_path = filedialog.askopenfilename(filetypes=[("MP4 files", "*.mp4"), ("AVI files", "*.avi"), ("All files", "*.*")])
        if self.video_path:
            messagebox.showinfo("Video Selected", f"Selected Video: {self.video_path}")
            self.log_message(f"Video selected: {self.video_path}")

    def load_video_on_start(self):
        # If you don't want the file dialog on startup, remove this call
        self.load_video()

    def stop_tracking_process(self):
        self.stop_tracking = True
        self.log_message("Tracking stopped by user.")

    def stop_monitoring(self):
        # Graceful shutdown
        self.stop_tracking = True
        try:
            if hasattr(self, 'pose') and self.pose:
                self.pose.close()
        except Exception:
            pass
        try:
            self.root.quit()
            self.root.destroy()
        except Exception:
            pass
        sys.exit(0)

    # --------------------- Canvas ---------------------
    def update_canvas(self, frame):
        # Convert to RGB and display on Tkinter canvas
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.img_tk = ImageTk.PhotoImage(Image.fromarray(img_rgb))
        # remove previous image to avoid stacking
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.img_tk)

    # --------------------- Tracking ---------------------
    def start_tracking(self):
        if not self.video_path:
            messagebox.showerror("Error", "Please select a video file first!")
            return

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.log_message("Unable to open video file.")
            return

        self.stop_tracking = False
        self.log_message("Tracking started.")

        try:
            while not self.stop_tracking:
                ret, frame = cap.read()
                if not ret:
                    self.log_message("End of video or error reading frame.")
                    break

                # NOTE: flipping the frame horizontally will swap left/right
                # If your landmark logic assumes camera-facing subject, you may remove flip
                frame = cv2.flip(frame, 1)
                frame = cv2.resize(frame, (800, 450))
                h, w, _ = frame.shape

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.pose.process(rgb_frame)

                if results.pose_landmarks:
                    self.mp_draw.draw_landmarks(frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)
                    landmarks = results.pose_landmarks.landmark

                    def get_landmark(idx):
                        lm = landmarks[idx]
                        return [lm.x * w, lm.y * h]

                    try:
                        left_shoulder = get_landmark(self.mp_pose.PoseLandmark.LEFT_SHOULDER.value)
                        right_shoulder = get_landmark(self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value)
                        left_elbow = get_landmark(self.mp_pose.PoseLandmark.LEFT_ELBOW.value)
                        right_elbow = get_landmark(self.mp_pose.PoseLandmark.RIGHT_ELBOW.value)
                        left_wrist = get_landmark(self.mp_pose.PoseLandmark.LEFT_WRIST.value)
                        right_wrist = get_landmark(self.mp_pose.PoseLandmark.RIGHT_WRIST.value)
                        left_hip = get_landmark(self.mp_pose.PoseLandmark.LEFT_HIP.value)
                        left_knee = get_landmark(self.mp_pose.PoseLandmark.LEFT_KNEE.value)
                        left_ankle = get_landmark(self.mp_pose.PoseLandmark.LEFT_ANKLE.value)

                        left_elbow_angle = self.tracker.calculate_angle(left_shoulder, left_elbow, left_wrist)
                        right_elbow_angle = self.tracker.calculate_angle(right_shoulder, right_elbow, right_wrist)
                        left_knee_angle = self.tracker.calculate_angle(left_hip, left_knee, left_ankle)
                        chest_distance = self.tracker.calculate_horizontal_distance(left_wrist, right_wrist)

                        # Update counters
                        self.tracker.left_reps, self.tracker.left_state = self.tracker.count_reps(
                            left_elbow_angle, self.tracker.left_reps, self.tracker.left_state)
                        self.tracker.right_reps, self.tracker.right_state = self.tracker.count_reps(
                            right_elbow_angle, self.tracker.right_reps, self.tracker.right_state)
                        self.tracker.count_pushups(left_elbow_angle, right_elbow_angle)
                        self.tracker.count_squats(left_knee_angle)
                        self.tracker.count_chest_fly(chest_distance)

                        # Overlay counts
                        cv2.putText(frame, f'Dumbbell Left: {self.tracker.left_reps}', (20, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        cv2.putText(frame, f'Dumbbell Right: {self.tracker.right_reps}', (20, 90),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        cv2.putText(frame, f'Push-ups: {self.tracker.pushup_reps}', (20, 130),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        cv2.putText(frame, f'Squats: {self.tracker.squat_reps}', (20, 170),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                        cv2.putText(frame, f'Chest Fly: {self.tracker.chest_fly_reps}', (20, 210),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                    except Exception as e:
                        # if any landmark access fails, log and continue
                        self.log_message(f"Landmark error: {e}")

                # Update canvas and Tkinter
                self.update_canvas(frame)
                self.root.update_idletasks()
                self.root.update()

                # small sleep to yield control and reduce CPU usage
                time.sleep(0.01)

        except Exception as e:
            self.log_message(f"Unexpected error: {e}")

        finally:
            try:
                cap.release()
            except Exception:
                pass
            self.log_message("Tracking stopped.")


# --------------------- Run App ---------------------
if __name__ == "__main__":
    FitnessApp()
