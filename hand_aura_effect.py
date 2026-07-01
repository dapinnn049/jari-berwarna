"""
Efek Aura/Glow Tangan Real-Time (mirip trend TikTok "aura hand effect")
------------------------------------------------------------------------
Cara kerja:
1. Webcam menangkap video secara real-time.
2. MediaPipe Hands mendeteksi landmark tangan (21 titik per tangan).
3. Kita ambil titik ujung jari (terutama telunjuk) sebagai "sumber cahaya".
4. Setiap posisi jari disimpan dalam sebuah trail (jejak), lalu digambar
   sebagai lingkaran-lingkaran gradient warna yang memudar (fade out)
   dan diberi efek blur (GaussianBlur) supaya terlihat seperti glow/aura.
5. Hasil glow di-overlay ke frame webcam asli dengan blending additive.

Install dulu library yang dibutuhkan:
    pip install opencv-python mediapipe numpy

Jalankan:
    python hand_aura_effect.py

Kontrol:
    - Tekan 'q' untuk keluar
    - Tekan 'c' untuk ganti skema warna (cycle warna aura)
"""

import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time
import colorsys

# ------------------------------------------------------------
# KONFIGURASI
# ------------------------------------------------------------
CAM_INDEX = 0                # ganti jika webcam bukan index 0
TRAIL_LENGTH = 40             # jumlah titik trail yang disimpan (makin besar = jejak makin panjang)
MAX_HANDS = 2                 # deteksi maksimal 2 tangan
GLOW_BLUR_KSIZE = 21          # ukuran blur untuk efek glow (harus ganjil)
BASE_RADIUS = 18              # radius awal titik glow (di ujung jari)
FADE_POWER = 1.8              # seberapa cepat trail memudar (>1 = lebih cepat pudar di ujung)
HUE_SPEED = 0.15              # kecepatan pergantian warna otomatis (efek rainbow pelan)

# Landmark ujung jari yang dipakai sebagai sumber glow (index MediaPipe Hands)
FINGER_TIPS = [4, 8, 12, 16, 20]   # jempol, telunjuk, tengah, manis, kelingking


class HandAuraEffect:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=MAX_HANDS,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        # Trail per-jari: dict {(hand_idx, finger_idx): deque of (x, y)}
        self.trails = {}
        self.color_mode = 0  # 0 = rainbow otomatis, 1 = ungu-pink, 2 = cyan-biru
        self.start_time = time.time()

    def get_color(self, offset=0.0):
        """Menghasilkan warna berdasarkan waktu supaya aura terasa hidup/berubah."""
        t = (time.time() - self.start_time) * HUE_SPEED + offset

        if self.color_mode == 0:
            hue = t % 1.0
        elif self.color_mode == 1:
            hue = 0.78 + 0.08 * np.sin(t * 2)   # rentang ungu-pink
        else:
            hue = 0.55 + 0.08 * np.sin(t * 2)   # rentang cyan-biru

        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
        return int(b * 255), int(g * 255), int(r * 255)  # BGR untuk OpenCV

    def update_trails(self, hand_landmarks_list, frame_w, frame_h):
        active_keys = set()

        for hand_idx, hand_landmarks in enumerate(hand_landmarks_list):
            for finger_idx in FINGER_TIPS:
                lm = hand_landmarks.landmark[finger_idx]
                x, y = int(lm.x * frame_w), int(lm.y * frame_h)

                key = (hand_idx, finger_idx)
                active_keys.add(key)

                if key not in self.trails:
                    self.trails[key] = deque(maxlen=TRAIL_LENGTH)
                self.trails[key].append((x, y))

        # Hapus trail tangan yang sudah tidak terdeteksi lagi
        for key in list(self.trails.keys()):
            if key not in active_keys:
                self.trails[key].popleft() if self.trails[key] else None
                if len(self.trails[key]) == 0:
                    del self.trails[key]

    def draw_glow_layer(self, frame_shape):
        """Gambar semua trail ke layer transparan (hitam) lalu di-blur jadi glow."""
        glow_layer = np.zeros(frame_shape, dtype=np.uint8)

        for (hand_idx, finger_idx), points in self.trails.items():
            n = len(points)
            if n == 0:
                continue

            color = self.get_color(offset=finger_idx * 0.07 + hand_idx * 0.3)

            for i, (x, y) in enumerate(points):
                # Titik terbaru (akhir deque) paling besar & terang,
                # titik lama (awal deque) mengecil & meredup -> efek trail.
                progress = (i + 1) / n
                alpha = progress ** FADE_POWER
                radius = max(1, int(BASE_RADIUS * alpha * (0.6 if finger_idx != 8 else 1.0)))

                faded_color = tuple(int(c * alpha) for c in color)
                cv2.circle(glow_layer, (x, y), radius, faded_color, -1, lineType=cv2.LINE_AA)

        # Blur untuk membuat efek cahaya menyebar (glow)
        glow_layer = cv2.GaussianBlur(glow_layer, (GLOW_BLUR_KSIZE, GLOW_BLUR_KSIZE), 0)
        return glow_layer

    def process(self, frame):
        frame = cv2.flip(frame, 1)  # mirror biar natural kayak cermin
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        if results.multi_hand_landmarks:
            self.update_trails(results.multi_hand_landmarks, w, h)
        else:
            # perlahan kosongkan trail kalau tangan hilang dari frame
            for key in list(self.trails.keys()):
                if self.trails[key]:
                    self.trails[key].popleft()
                else:
                    del self.trails[key]

        glow_layer = self.draw_glow_layer(frame.shape)

        # Blending additive: hasil = frame asli + glow (dibuat lebih terang di area cahaya)
        output = cv2.addWeighted(frame, 1.0, glow_layer, 1.2, 0)
        output = np.clip(output, 0, 255).astype(np.uint8)

        return output

    def close(self):
        self.hands.close()


def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("Tidak bisa membuka webcam. Coba ganti CAM_INDEX.")
        return

    effect = HandAuraEffect()
    print("Efek Aura Tangan aktif. Tekan 'q' untuk keluar, 'c' untuk ganti warna.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        output = effect.process(frame)

        cv2.imshow("Hand Aura Effect", output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            effect.color_mode = (effect.color_mode + 1) % 3

    effect.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
