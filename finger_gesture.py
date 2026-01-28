import cv2
import mediapipe as mp
from gtts import gTTS
import pygame
import os
import threading
import time

# --- Inisialisasi MediaPipe ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

# --- Mapping gesture ke suara ---
gesture_messages = {
    "ONE": "Halo",
    "TWO": "Perkenalkan nama saya Faiz Yanuar Hernando",
    "FIVE": "Salam kenal",
    "FIST": "Terima kasih",
}

# --- Inisialisasi pygame mixer ---
pygame.mixer.init()


# --- Fungsi pemutar suara di thread ---
def play_audio(text):
    """Mainkan audio dari text tanpa bentrok antar thread"""

    def _play():
        try:
            # Nama file unik per thread
            temp_file = f"temp_{int(time.time() * 1000)}.mp3"

            tts = gTTS(text=text, lang="id")
            tts.save(temp_file)

            pygame.mixer.music.load(temp_file)
            pygame.mixer.music.play()

            # Tunggu sampai audio selesai, lalu hapus file
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)

            os.remove(temp_file)

        except Exception as e:
            print(f"[ERROR] {e}")

    threading.Thread(target=_play, daemon=True).start()


# --- Fungsi deteksi gesture ---
def detect_gesture(hand_landmarks):
    finger_tips = [8, 12, 16, 20]
    thumb_tip = 4
    landmarks = hand_landmarks.landmark

    fingers = []
    for tip in finger_tips:
        fingers.append(landmarks[tip].y < landmarks[tip - 2].y)

    thumb = landmarks[thumb_tip].x < landmarks[thumb_tip - 2].x

    if fingers == [True, False, False, False]:
        return "ONE"
    elif fingers == [True, True, False, False]:
        return "TWO"
    elif all(fingers) and thumb:
        return "FIVE"
    elif not any(fingers) and not thumb:
        return "FIST"
    else:
        return None


# --- Loop utama ---
last_gesture = None

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    gesture = None

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            gesture = detect_gesture(hand_landmarks)

    if gesture and gesture in gesture_messages:
        text = gesture_messages[gesture]

        cv2.putText(
            frame,
            text,
            (50, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3,
            cv2.LINE_AA,
        )

        # Kalau gesture baru, langsung putar suaranya
        if gesture != last_gesture:
            play_audio(text)
            last_gesture = gesture

    cv2.imshow("Gesture Recognition", frame)

    # Tekan ESC untuk keluar
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
