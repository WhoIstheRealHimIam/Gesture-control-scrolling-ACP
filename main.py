#MAKE SURE THAT WHEN MAKING THE PALM THE PALM SHOULD FACE AWAY FROM THE SCREEN , the palm should not be shown the 5 fingers should be shown ./
import time
import pyautogui
import mediapipe as mp
import cv2

mpHands = mp.solutions.hands
trackHands = mpHands.Hands(max_num_hands=1, min_detection_confidence=0.7)
drawUtils = mp.solutions.drawing_utils


SCROLL_AMOUNT = 300
WAIT_TIME = 1

W, H = 640, 400


def read_gesture(points, hand_type):
   
    active_fingers = []
    finger_tip_ids = [
        mpHands.HandLandmark.INDEX_FINGER_TIP,
        mpHands.HandLandmark.MIDDLE_FINGER_TIP,
        mpHands.HandLandmark.RING_FINGER_TIP,
        mpHands.HandLandmark.PINKY_TIP
    ]

   
    for tip in finger_tip_ids:
        if points.landmark[tip].y < points.landmark[tip - 2].y:
            active_fingers.append(1)

   
    thumb = points.landmark[mpHands.HandLandmark.THUMB_TIP]
    idx_dip = points.landmark[mpHands.HandLandmark.INDEX_FINGER_DIP]

    if (hand_type == "Right" and thumb.x > idx_dip.x) or \
       (hand_type == "Left" and thumb.x < idx_dip.x):
        active_fingers.append(1)

    count = sum(active_fingers)

    if count == 5:
        return "scroll_up"
    if count == 0:
        return "scroll_down"
    return "None"



cam = cv2.VideoCapture(0)
cam.set(3, W)
cam.set(4, H)

lastScroll, prevTime = 0, 0

print("Gesture controlled scrolling \n make fist to scroll down \n make palm to scrool up")

while cam.isOpened():
    success, frame = cam.read()
    if not success:
        break

    frame = cv2.flip(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), 1)
    res = trackHands.process(frame)

    move, handName = "None", "Detecting"

    if res.multi_hand_landmarks:
        for handDetected, info in zip(res.multi_hand_landmarks, res.multi_handedness):
            handName = info.classification[0].label
            move = read_gesture(handDetected, handName)

            
            drawUtils.draw_landmarks(
                frame, handDetected, mpHands.HAND_CONNECTIONS,
                drawUtils.DrawingSpec(color=(0, 200, 255), thickness=2, circle_radius=4),
                drawUtils.DrawingSpec(color=(120, 0, 255), thickness=2)
            )

            
            if time.time() - lastScroll > WAIT_TIME:
                if move == "scroll_up":
                    pyautogui.scroll(SCROLL_AMOUNT)
                elif move == "scroll_down":
                    pyautogui.scroll(-SCROLL_AMOUNT)
                lastScroll = time.time()

   
    fps = 1 / (time.time() - prevTime) if (time.time() - prevTime) != 0 else 0
    prevTime = time.time()

    cv2.putText(frame, f"{handName} | {move} | FPS:{int(fps)}", (10, 35),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 100), 2)

    cv2.imshow("Hand gesture scroll , (read the code above)", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
