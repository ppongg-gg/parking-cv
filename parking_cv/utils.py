"""Drawing utilities for car counter."""
import cv2

COLOR_CAR = (40, 200, 40)


def draw_cars(frame, boxes):
    """Draw bounding boxes and index labels for detected cars."""
    for i, (x, y, w, h) in enumerate(boxes, 1):
        cv2.rectangle(frame, (x, y), (x + w, y + h), COLOR_CAR, 2)
        cv2.putText(frame, str(i), (x + 4, y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def draw_count_hud(frame, count):
    """Draw car count HUD in top-right corner."""
    h, w = frame.shape[:2]
    bx, by = w - 160, 10
    cv2.rectangle(frame, (bx, by), (w - 10, by + 58), (20, 20, 20), -1)
    cv2.rectangle(frame, (bx, by), (w - 10, by + 58), (80, 80, 80), 1)
    cv2.putText(frame, "CARS DETECTED", (bx + 6, by + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)
    cv2.putText(frame, str(count), (bx + 8, by + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLOR_CAR, 2)
    return frame
