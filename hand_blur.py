import cv2
import mediapipe as mp


CAMERA_INDEX = 0
WINDOW_NAME = ""
BLUR_KERNEL = (51, 51)


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


def is_finger_up(hand_landmarks, tip_id, pip_id):
    tip_y = hand_landmarks.landmark[tip_id].y
    pip_y = hand_landmarks.landmark[pip_id].y
    return tip_y < pip_y


def is_two_fingers(hand_landmarks):
    index_up = is_finger_up(
        hand_landmarks,
        mp_hands.HandLandmark.INDEX_FINGER_TIP,
        mp_hands.HandLandmark.INDEX_FINGER_PIP
    )

    middle_up = is_finger_up(
        hand_landmarks,
        mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_PIP
    )

    ring_up = is_finger_up(
        hand_landmarks,
        mp_hands.HandLandmark.RING_FINGER_TIP,
        mp_hands.HandLandmark.RING_FINGER_PIP
    )

    pinky_up = is_finger_up(
        hand_landmarks,
        mp_hands.HandLandmark.PINKY_TIP,
        mp_hands.HandLandmark.PINKY_PIP
    )

    return index_up and middle_up and not ring_up and not pinky_up


def draw_status(frame, text, color):
    cv2.rectangle(frame, (20, 20), (760, 80), (0, 0, 0), -1)

    cv2.putText(
        frame,
        text,
        (35, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        color,
        2
    )


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Kamera tidak terbuka.")
        print("Coba ubah CAMERA_INDEX dari 0 ke 1 atau 2.")
        return

    print("Program berjalan...")
    print("Tunjukkan 2 jari untuk membuat webcam blur.")
    print("Tekan Q untuk keluar.")

    while True:
        success, frame = cap.read()

        if not success:
            print("Gagal membaca kamera.")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb_frame)

        blur_active = False

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                if is_two_fingers(hand_landmarks):
                    blur_active = True

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        if blur_active:
            output_frame = cv2.GaussianBlur(frame, BLUR_KERNEL, 0)

            # draw_status(
            #     output_frame,
            #     "2 JARI TERDETEKSI - WEBCAM BLUR",
            #     (0, 0, 255)
            # )
        else:
            output_frame = frame.copy()

            # draw_status(
            #     output_frame,
            #     "NORMAL - TUNJUKKAN 2 JARI UNTUK BLUR",
            #     (0, 255, 0)
            # )

        cv2.imshow(WINDOW_NAME, output_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()