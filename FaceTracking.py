import cv2
import numpy as np

# Initialize Kalman filter parameters
dt = 1.0  # Time step
F = np.array([[1, dt, 0, 0], [0, 1, 0, 0], [0, 0, 1, dt], [0, 0, 0, 1]])  # State transition matrix
H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])  # Measurement matrix
Q = np.eye(4) * 0.01  # Process noise covariance
R = np.eye(2) * 0.1  # Measurement noise covariance
state = np.zeros((4, 1))  # Initial state [x, dx, y, dy]
covariance = np.eye(4) * 1000  # Initial covariance matrix

# Initialize OpenCV's Haarcascades for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml')

# Open a video stream
#cap = cv2.VideoCapture('path/to/video.mp4')        #for video file input
cap= cv2.VideoCapture(0)                            #for webcam input

# Tracking
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces using Haarcascades
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Kalman filter prediction step
        state = np.dot(F, state)
        covariance = np.dot(np.dot(F, covariance), F.T) + Q

        # Kalman filter update step (measurement)
        measurement = np.array([[x + w / 2], [y + h / 2]])
        y = measurement - np.dot(H, state)
        S = np.dot(np.dot(H, covariance), H.T) + R
        K = np.dot(np.dot(covariance, H.T), np.linalg.inv(S))
        state = state + np.dot(K, y)
        covariance = np.dot((np.eye(4) - np.dot(K, H)), covariance)

        # Draw the predicted state (Kalman filter estimate) as a rectangle
        predicted_x, predicted_y = int(state[0, 0]), int(state[2, 0])
        cv2.rectangle(frame, (predicted_x - w // 2, predicted_y - h // 2), (predicted_x + w // 2, predicted_y + h // 2), (0, 255, 0), 2)

    cv2.imshow('Face Detection with Kalman Filter', frame)

    if cv2.waitKey(1) & 0xFF == ord('x'):
        break

# Release the webcam and close all windows
cap.release()
cv2.destroyAllWindows()