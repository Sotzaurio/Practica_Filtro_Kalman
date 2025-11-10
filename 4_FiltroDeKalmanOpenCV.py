import cv2
import numpy as np

# Variables globales
measured = []
predicted = []
dr_frame = np.zeros((400, 400, 3), np.uint8)
mouse_pos = np.array([[0.], [0.]], np.float32)

# Movimiento libre (sin clic)
def on_mouse(event, x, y, flags, param):
    global mouse_pos, measured
    mouse_pos = np.array([[np.float32(x)], [np.float32(y)]])
    measured.append((x, y))

def paint_canvas():
    for i in range(len(measured) - 1):
        cv2.line(dr_frame, measured[i], measured[i + 1], (0, 255, 0), 1)
    for i in range(len(predicted) - 1):
        cv2.line(dr_frame, predicted[i], predicted[i + 1], (0, 0, 255), 1)

def reset_canvas():
    global measured, predicted, dr_frame
    measured = []
    predicted = []
    dr_frame = np.zeros((400, 400, 3), np.uint8)

def window_closed(name="Output"):
    return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1

# Filtro Kalman
kalman = cv2.KalmanFilter(4, 2)
kalman.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
kalman.transitionMatrix = np.array([[1, 0, 1, 0],
                                    [0, 1, 0, 1],
                                    [0, 0, 1, 0],
                                    [0, 0, 0, 1]], np.float32)
kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03

# Interfaz
cv2.namedWindow("Output")
cv2.setMouseCallback("Output", on_mouse)

# Loop
while True:
    if window_closed():
        break

    kalman.correct(mouse_pos)
    prediction = kalman.predict()
    predicted.append((int(prediction[0]), int(prediction[1])))

    paint_canvas()
    cv2.imshow("Output", dr_frame)

    key = cv2.waitKey(20) & 0xFF
    if key == 27:  # ESC para salir
        break
    elif key == 32:  # SPACE para limpiar
        reset_canvas()

cv2.destroyAllWindows()