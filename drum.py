import cv2
import pygame
import time
import os
import math
import numpy as np

import mediapipe as mp
mp_hands = mp.solutions.hands

pygame.mixer.pre_init(44100, -16, 2, 512)
pygame.mixer.init() 

hands = mp_hands.Hands(
    static_image_mode=False,     
    max_num_hands=2,             
    min_detection_confidence=0.7, 
    min_tracking_confidence=0.7   
)

print("=" * 60)
print("🥁 OpenCV Hybrid Drum Pad (Bug Fixed Version) 🥁")
print("💡 1. 원 밖에서 안으로 들어올 때 칼박자 인식!")
print("💡 2. 원 안에서 대기 중일 때 앞으로 쿡 찌르면 인식!")
print("=" * 60)

SOUNDS_FOLDER = "sounds"
sound_names = ["crash.wav", "ride.wav", "tom1.wav", "tom2.wav", 
               "hihat.wav", "snare.wav", "rimshot.wav", "bass.wav"]
drum_sounds = []

for name in sound_names:
    path = os.path.join(SOUNDS_FOLDER, name)
    try:
        drum_sounds.append(pygame.mixer.Sound(path))
    except Exception:
        drum_sounds.append(None)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

circles = [
    [140, 150, 45], [260, 130, 45], [380, 130, 45], [500, 150, 45],  
    [80,  350, 45], [220, 350, 45], [420, 350, 45], [560, 350, 45] ,
  [95,  330, 45], [245, 330, 45], [395, 330, 45], [545, 330, 45]   
]
pad_names = ["CRASH", "RIDE", "TOM 1", "TOM 2", "HI-HAT", "SNARE", "RIMSHOT", "BASS"]
pad_colors = [
    (0, 200, 255), (0, 150, 255), (255, 0, 150), (200, 0, 255),  
    (0, 255, 255), (0, 0, 255), (255, 150, 0), (0, 255, 0)      
]

pad_light_timers = [0.0] * 8

thrust_states = {} 

window_name = "OpenCV Circle Drum Pad"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

while cap.isOpened():
    current_time = time.time()
    success, frame = cap.read()
    if not success: break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)
    
    active_hand_ids = set()
    
    if result.multi_hand_landmarks:
        for hand_idx, hand_landmarks in enumerate(result.multi_hand_landmarks):
            active_hand_ids.add(hand_idx)
            if hand_idx not in thrust_states:
                thrust_states[hand_idx] = [[False, False, 0.0] for _ in range(8)]

            tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            mcp = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]
            
            fx, fy = int(tip.x * w), int(tip.y * h)
            mx, my = int(mcp.x * w), int(mcp.y * h)
            
            current_finger_size = math.sqrt((fx - mx)**2 + (fy - my)**2)
            
            cv2.circle(frame, (fx, fy), 6, (255, 255, 255), 2)
            cv2.circle(frame, (fx, fy), 2, (0, 0, 255), -1)

            for i in range(8):
                dcx, dcy, dr = circles[i]
                dist = math.sqrt((dcx - fx)**2 + (dcy - fy)**2)
                
                is_inside = dist <= (dr + 15)
                
                if is_inside:
                    prev_is_hit, was_inside, prev_size = thrust_states[hand_idx][i]
                    
                    if not was_inside:
                        if not prev_is_hit:
                            if drum_sounds[i] is not None:
                                drum_sounds[i].play()
                            pad_light_timers[i] = current_time
                            thrust_states[hand_idx][i][0] = True 
                        thrust_states[hand_idx][i][1] = True
                        thrust_states[hand_idx][i][2] = current_finger_size
                        continue
                    
                    size_delta = current_finger_size - prev_size
                    
                    if size_delta > 8.0 and not prev_is_hit:
                        if drum_sounds[i] is not None:
                            drum_sounds[i].play()
                        pad_light_timers[i] = current_time
                        thrust_states[hand_idx][i][0] = True
                        
                    elif size_delta < -2.0:
                        thrust_states[hand_idx][i][0] = False
                        
                    thrust_states[hand_idx][i][2] = current_finger_size
                else:
                    thrust_states[hand_idx][i] = [False, False, current_finger_size]

    for h_id in list(thrust_states.keys()):
        if h_id not in active_hand_ids:
            del thrust_states[h_id]

    for i in range(8):
        dcx, dcy, dr = circles[i]
        if current_time - pad_light_timers[i] < 0.12:
            cv2.circle(frame, (dcx, dcy), dr, pad_colors[i], -1)
            text_color = (255, 255, 255)
        else:
            cv2.circle(frame, (dcx, dcy), dr, pad_colors[i], 3)
            text_color = pad_colors[i]
            
        text_w = len(pad_names[i]) * 10
        tx = dcx - (text_w // 2) + 5
        ty = dcy + 6
        cv2.putText(frame, pad_names[i], (tx, ty), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.45, text_color, 1, cv2.LINE_AA)

    cv2.rectangle(frame, (0, 0), (640, 40), (20, 20, 20), -1)

    cv2.imshow(window_name, frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()