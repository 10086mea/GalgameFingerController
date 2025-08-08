import cv2
import time
import HandTrackingModule as htm
import pyautogui
import math
import numpy as np

# =================================================================================
# --- 控制参数 (可根据你的习惯和摄像头性能调整) ---
# =================================================================================
# 摄像头分辨率
wCam, hCam = 720, 480
# 屏幕分辨率
wScr, hScr = pyautogui.size()

# --- [新增] 鼠标灵敏度 ---
# 值越大，鼠标在屏幕上移动越快。1.0为默认速度。建议范围 1.0 ~ 2.5
MOUSE_SENSITIVITY = 2.5

# --- [新增] 滚动模式参数 ---
# [进入滚动模式] 的双指并拢距离阈值（单位：像素）。
SCROLL_GESTURE_THRESHOLD = 25
# [滚动速度] 乘数。值越大，手移动时页面滚动越快。
SCROLL_SPEED_FACTOR = 3

# --- [手控模式] 食指拍击点击参数 ---
TAP_CLICK_VELOCITY_THRESHOLD = 50

# --- [鼠标模式] 捏合点击参数 ---
# [新增] [捏合点击] 的距离阈值 (单位: 像素)。拇指(4)和食指(6)的距离小于此值，视为点击。
MOUSE_MODE_CLICK_DISTANCE_THRESHOLD = 23

# --- [鼠标模式] 移动平滑度 ---
SMOOTHENING = 7

# --- 手势灵敏度 (用于模式切换和设置菜单) ---
MODE_SWITCH_DISTANCE_THRESHOLD = 25
SETTINGS_ENTER_THRESHOLD = 35
SETTINGS_EXIT_THRESHOLD = 55
SETTINGS_MOVE_THRESHOLD = 50
SETTINGS_HOLD_DURATION = 0.5

# =================================================================================
# --- 冷却参数 (防止操作过于频繁，单位：帧) ---
# =================================================================================
CLICK_COOLDOWN_FRAMES = 3
MODE_SWITCH_COOLDOWN_FRAMES = 10

# =================================================================================
# --- 键盘/鼠标映射 (请根据你的游戏按键进行修改) ---
# =================================================================================
KEY_CLICK = 'enter'
KEY_SAVE = 's'
KEY_LOAD = 'l'
KEY_SKIP = 'ctrl'
# [修改] 调整了pyautogui的滚动函数参数，这里的值现在作为基础乘数
SCROLL_AMOUNT = 50

# --- 状态变量 (无需修改) ---
control_mode = "HAND"  # "HAND" 或 "MOUSE"
pTime = 0
is_in_settings_mode = False
settings_gesture_start_time = None
settings_mode_origin = (0, 0)
action_triggered = False
is_skip_active = False
click_cooldown = 0
mode_switch_cooldown = 0
click_effects = []
backlog_scroll_up = True
is_mouse_down = False  # [新增] 用于跟踪鼠标左键是否处于按下状态

# 用于拍击检测
prev_index_y = 0
prev_vel_y = 0

# 用于鼠标平滑
plocX, plocY = 0, 0
clocX, clocY = 0, 0

# --- [新增] 用于滚动检测 ---
prev_scroll_y = 0

# --- 初始化 ---
cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)
hand_detector = htm.handDetector(maxHands=2, detectionCon=0.8, trackCon=0.8)
pyautogui.PAUSE = 0


def draw_text(img, text, pos, color=(255, 0, 255), scale=2, thickness=2):
    """在图像上绘制带有轮廓的文本"""
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_PLAIN, scale, (0, 0, 0), thickness + 3)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_PLAIN, scale, color, thickness)


def calculate_angle(lmList, p1, p2, p3):
    """计算由三个点形成的角度"""
    if not (len(lmList) > p1 and len(lmList) > p2 and len(lmList) > p3):
        return 0
    x1, y1 = lmList[p1][1:]
    x2, y2 = lmList[p2][1:]
    x3, y3 = lmList[p3][1:]
    angle = math.degrees(math.atan2(y3 - y2, x3 - x2) -
                         math.atan2(y1 - y2, x1 - y2))
    if angle < 0: angle += 360
    if angle > 180: angle = 360 - angle
    return angle


# --- 主循环 ---
while True:
    cTime = time.time()
    success, img = cap.read()
    if not success:
        continue
    img = cv2.flip(img, 1)

    img = hand_detector.findHands(img, draw=False)
    if mode_switch_cooldown > 0: mode_switch_cooldown -= 1
    if click_cooldown > 0: click_cooldown -= 1

    if hand_detector.results.multi_hand_landmarks:
        for hand_index, handLms in enumerate(hand_detector.results.multi_hand_landmarks):
            hand_detector.mpDraw.draw_landmarks(img, handLms, hand_detector.mpHands.HAND_CONNECTIONS)
            current_hand_lmList = []
            for id, lm in enumerate(handLms.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                current_hand_lmList.append([id, cx, cy])
            hand_detector.lmList = current_hand_lmList

            hand_label = "Unknown"
            if hand_detector.results.multi_handedness:
                hand_label = hand_detector.results.multi_handedness[hand_index].classification[0].label

            fingers = hand_detector.fingersUp()

            if hand_label == "Left":
                if control_mode == "HAND":
                    if len(hand_detector.lmList) > 8:
                        dist_pinch, _, _ = hand_detector.findDistance(4, 8, img, draw=False)
                        if dist_pinch < MODE_SWITCH_DISTANCE_THRESHOLD and mode_switch_cooldown == 0:
                            print("[Mode Switch] HAND -> MOUSE")
                            control_mode = "MOUSE"
                            mode_switch_cooldown = MODE_SWITCH_COOLDOWN_FRAMES
                elif control_mode == "MOUSE":
                    if fingers == [1, 1, 1, 1, 1] and mode_switch_cooldown == 0:
                        print("[Mode Switch] MOUSE -> HAND")
                        control_mode = "HAND"
                        mode_switch_cooldown = MODE_SWITCH_COOLDOWN_FRAMES

            elif hand_label == "Right":
                if control_mode == "HAND":
                    # [FIX] 恢复手控模式下的核心逻辑
                    if len(hand_detector.lmList) > 12:
                        thumb_tip = hand_detector.lmList[4]
                        index_tip = hand_detector.lmList[8]
                        middle_tip = hand_detector.lmList[12]

                        # 1. 食指拍击检测
                        index_y = index_tip[2]
                        delta_time = cTime - pTime
                        if delta_time > 0 and not is_in_settings_mode:
                            vel_y = (index_y - prev_index_y) / delta_time
                            if vel_y < 0 and prev_vel_y > TAP_CLICK_VELOCITY_THRESHOLD and click_cooldown == 0:
                                print(f"[Action] Click (Tap Velocity: {int(prev_vel_y)} px/s)")
                                pyautogui.press(KEY_CLICK)
                                click_effects.append({'pos': (index_tip[1], index_y), 'radius': 5, 'alpha': 1.0})
                                click_cooldown = CLICK_COOLDOWN_FRAMES
                                vel_y = 0
                                prev_vel_y = 0
                            prev_vel_y = vel_y
                        prev_index_y = index_y

                        # 2. 设置菜单检测
                        dist_click, _, _ = hand_detector.findDistance(4, 8, img, draw=False)
                        dist_settings, _, _ = hand_detector.findDistance(4, 12, img, draw=False)
                        is_settings_gesture_enter = dist_click < SETTINGS_ENTER_THRESHOLD and dist_settings < SETTINGS_ENTER_THRESHOLD

                        if is_in_settings_mode:
                            if not (dist_click < SETTINGS_EXIT_THRESHOLD and dist_settings < SETTINGS_EXIT_THRESHOLD):
                                is_in_settings_mode = False
                                if is_skip_active: pyautogui.keyUp(KEY_SKIP); is_skip_active = False
                        else:
                            if is_settings_gesture_enter:
                                if settings_gesture_start_time is None:
                                    settings_gesture_start_time = cTime
                                elif cTime - settings_gesture_start_time > SETTINGS_HOLD_DURATION:
                                    is_in_settings_mode = True
                                    settings_mode_origin = ((thumb_tip[1] + index_tip[1] + middle_tip[1]) // 3,
                                                            (thumb_tip[2] + index_tip[2] + middle_tip[2]) // 3)
                                    action_triggered = False
                                    settings_gesture_start_time = None
                            else:
                                settings_gesture_start_time = None

                # --- B. 鼠标模式 (MOUSE) ---
                elif control_mode == "MOUSE":
                    if len(hand_detector.lmList) > 12:
                        index_tip = hand_detector.lmList[8]
                        middle_tip = hand_detector.lmList[12]

                        try:
                            dist_scroll, _, _ = hand_detector.findDistance(8, 12, img, draw=False)

                            if dist_scroll is not None and dist_scroll < SCROLL_GESTURE_THRESHOLD:
                                # --- A. 进入滚动模式 ---
                                draw_text(img, "SCROLLING", (220, 80), color=(0, 255, 255), scale=1.5)
                                cv2.line(img, (index_tip[1], index_tip[2]), (middle_tip[1], middle_tip[2]),
                                         (0, 255, 255), 3)
                                cv2.circle(img, (index_tip[1], index_tip[2]), 10, (0, 255, 255), cv2.FILLED)
                                cv2.circle(img, (middle_tip[1], middle_tip[2]), 10, (0, 255, 255), cv2.FILLED)

                                index_y = hand_detector.lmList[8][2]
                                middle_y = hand_detector.lmList[12][2]
                                current_y = (index_y + middle_y) / 2

                                if prev_scroll_y != 0:
                                    delta_y = current_y - prev_scroll_y
                                    scroll_val = int(delta_y * SCROLL_SPEED_FACTOR)
                                    if scroll_val != 0:
                                        pyautogui.scroll(scroll_val)
                                        print(f"[Action] Scroll ({scroll_val})")
                                prev_scroll_y = current_y

                            else:
                                # --- B. 进入常规鼠标移动和点击模式 ---
                                prev_scroll_y = 0

                                margin_x = wCam * (1 - 1 / MOUSE_SENSITIVITY) / 2
                                margin_y = hCam * (1 - 1 / MOUSE_SENSITIVITY) / 2
                                x1, y1 = index_tip[1], index_tip[2]
                                x3 = np.interp(x1, (margin_x, wCam - margin_x), (0, wScr))
                                y3 = np.interp(y1, (margin_y, hCam - margin_y), (0, hScr))
                                x3 = np.clip(x3, 0, wScr)
                                y3 = np.clip(y3, 0, hScr)
                                clocX = plocX + (x3 - plocX) / SMOOTHENING
                                clocY = plocY + (y3 - plocY) / SMOOTHENING
                                pyautogui.moveTo(clocX, clocY)
                                cv2.circle(img, (x1, y1), 15, (255, 0, 0), cv2.FILLED)
                                plocX, plocY = clocX, clocY

                                dist_click, _, _ = hand_detector.findDistance(4, 6, img)

                                if dist_click is not None:
                                    print(f"[Debug] Mouse (Distance: {int(dist_click)})")

                                    if dist_click < MOUSE_MODE_CLICK_DISTANCE_THRESHOLD:
                                        if not is_mouse_down:
                                            pyautogui.mouseDown(button='left')
                                            is_mouse_down = True
                                            print("[Action] Mouse Down")
                                        cv2.circle(img, (hand_detector.lmList[4][1], hand_detector.lmList[4][2]), 15,
                                                   (0, 255, 0), cv2.FILLED)
                                        cv2.circle(img, (hand_detector.lmList[6][1], hand_detector.lmList[6][2]), 15,
                                                   (0, 255, 0), cv2.FILLED)
                                    else:
                                        if is_mouse_down:
                                            pyautogui.mouseUp(button='left')
                                            is_mouse_down = False
                                            print("[Action] Mouse Up")

                        except Exception as e:
                            # print(f"An error occurred in mouse mode: {e}")
                            prev_scroll_y = 0
                            pass

    # 4. 绘制UI和特效
    overlay = img.copy()

    if is_in_settings_mode and control_mode == "HAND":
        if len(hand_detector.lmList) > 12:  # [FIX] 增加安全检查
            origin_x, origin_y = settings_mode_origin
            thumb_tip, index_tip, middle_tip = hand_detector.lmList[4], hand_detector.lmList[8], hand_detector.lmList[
                12]
            settings_center_x = (thumb_tip[1] + index_tip[1] + middle_tip[1]) // 3
            settings_center_y = (thumb_tip[2] + index_tip[2] + middle_tip[2]) // 3
            dx, dy = settings_center_x - origin_x, settings_center_y - origin_y

            cv2.circle(overlay, (origin_x, origin_y), SETTINGS_MOVE_THRESHOLD, (255, 255, 255), 2)
            cv2.circle(overlay, (settings_center_x, settings_center_y), 15, (0, 255, 255), cv2.FILLED)
            active_color, inactive_color = (0, 255, 0), (255, 255, 255)

            draw_text(overlay, "Save", (origin_x - 40, origin_y - SETTINGS_MOVE_THRESHOLD - 20),
                      active_color if dy < -SETTINGS_MOVE_THRESHOLD else inactive_color)
            draw_text(overlay, "Load", (origin_x - 40, origin_y + SETTINGS_MOVE_THRESHOLD + 40),
                      active_color if dy > SETTINGS_MOVE_THRESHOLD else inactive_color)
            draw_text(overlay, "Backlog", (origin_x - SETTINGS_MOVE_THRESHOLD - 150, origin_y + 10),
                      active_color if dx < -SETTINGS_MOVE_THRESHOLD else inactive_color)
            draw_text(overlay, "Skip", (origin_x + SETTINGS_MOVE_THRESHOLD + 80, origin_y + 10),
                      active_color if dx > SETTINGS_MOVE_THRESHOLD else inactive_color)

            if dx > SETTINGS_MOVE_THRESHOLD and abs(dx) > abs(dy):
                if not is_skip_active: pyautogui.keyDown(KEY_SKIP); is_skip_active = True
            else:
                if is_skip_active: pyautogui.keyUp(KEY_SKIP); is_skip_active = False

            if not action_triggered:
                if dx < -SETTINGS_MOVE_THRESHOLD and abs(dx) > abs(dy):
                    if backlog_scroll_up:
                        pyautogui.scroll(SCROLL_AMOUNT)
                    else:
                        pyautogui.rightClick()
                    backlog_scroll_up = not backlog_scroll_up
                    action_triggered = True
                elif dy < -SETTINGS_MOVE_THRESHOLD and abs(dy) > abs(dx):
                    pyautogui.press(KEY_SAVE);
                    print("[Action] Save State");
                    action_triggered = True
                elif dy > SETTINGS_MOVE_THRESHOLD and abs(dy) > abs(dx):
                    pyautogui.press(KEY_LOAD);
                    print("[Action] Load State");
                    action_triggered = True

            if abs(dx) < SETTINGS_MOVE_THRESHOLD and abs(dy) < SETTINGS_MOVE_THRESHOLD:
                action_triggered = False

    # 点击特效
    for effect in click_effects[:]:
        alpha = effect.get('alpha', 1.0)
        radius = int(effect.get('radius', 1))
        effect_overlay = overlay.copy()
        cv2.circle(effect_overlay, effect['pos'], radius, (255, 100, 255), -1)
        overlay = cv2.addWeighted(effect_overlay, alpha, overlay, 1 - alpha, 0)
        effect['radius'] += 4
        effect['alpha'] -= 0.1
        if effect['alpha'] <= 0: click_effects.remove(effect)

    img = cv2.addWeighted(overlay, 0.5, img, 0.5, 0)

    # 状态信息显示
    delta_time = cTime - pTime
    fps = 1 / delta_time if delta_time > 0 else 0
    pTime = cTime
    draw_text(img, f"FPS: {int(fps)}", (20, 40), scale=1.5)

    mode_color = (0, 255, 0) if control_mode == "HAND" else (255, 0, 0)
    draw_text(img, f"MODE: {control_mode}", (20, 80), color=mode_color, scale=1.5)

    if settings_gesture_start_time is not None:
        draw_text(img, "Holding for Settings...", (20, 120), scale=1.5)

    cv2.imshow("Galgame Controller (Finger Only)", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        if is_skip_active: pyautogui.keyUp(KEY_SKIP)
        break

cap.release()
cv2.destroyAllWindows()
