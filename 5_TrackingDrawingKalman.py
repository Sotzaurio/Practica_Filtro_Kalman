import cv2
from TrackerClassKalman import Tracker

# Abre el video
cap = cv2.VideoCapture("TrackVideo.mp4")  # asegúrate de que este archivo existe

# Filtro de fondo KNN
bg_subtractor = cv2.createBackgroundSubtractorKNN()
history_length = 20
bg_subtractor.setHistory(history_length)

# Kernels para limpieza
erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 7))

# Lista de rastreadores
senators = []
num_history_frames_populated = 0

while True:
    grabbed, frame = cap.read()
    if not grabbed:
        break

    # Máscara del primer plano
    fg_mask = bg_subtractor.apply(frame)

    # Esperar a que se acumule suficiente historia
    if num_history_frames_populated < history_length:
        num_history_frames_populated += 1
        continue

    # Umbral, erosión y dilatación
    _, thresh = cv2.threshold(fg_mask, 127, 255, cv2.THRESH_BINARY)
    cv2.erode(thresh, erode_kernel, thresh, iterations=2)
    cv2.dilate(thresh, dilate_kernel, thresh, iterations=2)

    # Contornos
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Convertir a HSV
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Si aún no hay rastreadores, crearlos
    should_initialize_senators = len(senators) == 0
    id = 0
    for c in contours:
        if cv2.contourArea(c) > 500:
            (x, y, w, h) = cv2.boundingRect(c)
            if should_initialize_senators:
                senators.append(Tracker(id, hsv_frame, (x, y, w, h)))
            id += 1

    # Actualizar todos los rastreadores
    for senator in senators:
        senator.update(frame, hsv_frame)

    # Mostrar resultado
    cv2.imshow("Senators Tracked", frame)

    # Salir con ESC
    k = cv2.waitKey(30)
    if k == 27:
        break

cap.release()
cv2.destroyAllWindows()