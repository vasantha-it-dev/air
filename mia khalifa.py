import math
import random
import sys
import threading
import time
import tkinter
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd
from mediapipe.tasks.python import BaseOptions, vision

SR = 44100
MODEL = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
WINDOW = "Air Guitar"



INSTRUMENTS = ["ACOUSTIC", "ELECTRIC", "BASS", "HARP", "SYNTH", "BELL"]
instrument = 0                
echo_on = True


def pluck_model(freq, seconds, fade, softness):
    n = int(SR / freq - 0.5)
    ratio = freq / (SR / (n + 0.5))             
    total = int(seconds * SR * ratio) + 2 * n + 2
    y = np.zeros(total)
    burst = np.random.uniform(-1, 1, n + 1)
    y[:n + 1] = np.convolve(burst, np.ones(softness) / softness, mode="same")
    decay = 0.001 ** (1 / (fade * freq))
    for i in range(n + 1, total, n):
        m = min(n, total - i)
        y[i:i + m] = decay * 0.5 * (y[i - n:i - n + m] + y[i - n - 1:i - n - 1 + m])
    return np.interp(np.arange(int(seconds * SR)) * ratio, np.arange(total), y)


def make_note(freq, name):
    t = np.arange(int(2.5 * SR)) / SR
    if name == "ACOUSTIC":
        out = pluck_model(freq, 2.5, 2.5, 1)
    elif name == "ELECTRIC":                    
        out = pluck_model(freq, 2.5, 4.0, 2)
        out = np.tanh(6 * out / np.max(np.abs(out))) * np.exp(-t)
    elif name == "BASS":                       
        out = pluck_model(freq / 2, 2.5, 3.0, 8)
    elif name == "HARP":
        out = pluck_model(freq * 2, 2.5, 2.0, 6)
    elif name == "SYNTH":                       
        out = sum(np.sin(2 * np.pi * freq * d * k * t) / k
                  for d in (0.997, 1.003) for k in range(1, 6))
        out *= np.minimum(t / 0.04, 1) * np.exp(-1.5 * t)
    else:                                      
        out = sum(a * np.sin(2 * np.pi * freq * m * t) * np.exp(-d * t)
                  for m, a, d in ((1, 1, 1.5), (2.76, .6, 2.5), (5.4, .3, 4)))
        out *= np.minimum(t / 0.003, 1)
    out = out - np.mean(out)
    out[-2000:] *= np.linspace(1, 0, 2000)      
    level = 0.55 if name in ("ELECTRIC", "SYNTH") else 1.0
    return (level * out / np.max(np.abs(out))).astype(np.float32)


sounds = {}                 
playing = {}             
lock = threading.Lock()
echo = np.zeros(int(0.24 * SR), np.float32)
echo_pos = 0


def play(sid, midi, strength):
    key = (instrument, midi)
    if key not in sounds:
        sounds[key] = make_note(440 * 2 ** ((midi - 69) / 12), INSTRUMENTS[instrument])
    with lock:
        playing[sid] = [sounds[key] * strength, 0]


def stop(sid):
    with lock:
        playing.pop(sid, None)


def audio_callback(outdata, frames, time_info, status):
    global echo_pos
    mix = np.zeros(frames, np.float32)
    with lock:
        for sid, voice in list(playing.items()):
            sound, pos = voice
            chunk = sound[pos:pos + frames]
            mix[:len(chunk)] += chunk
            voice[1] = pos + frames
            if voice[1] >= len(sound):
                del playing[sid]
    mix *= 0.35
    slots = (echo_pos + np.arange(frames)) % len(echo)
    if echo_on:
        mix += 0.35 * echo[slots]
    echo[slots] = mix
    echo_pos = (echo_pos + frames) % len(echo)
    outdata[:, 0] = np.tanh(mix)                

GRAB_END, GRAB_BODY = 30, 24          
MIN_LENGTH, MAX_PULL = 60, 40
SCALE = 1.0                          
DOUBLE_PINCH = 0.7                  
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


class String:
    def __init__(self, sid, a):
        self.id, self.a, self.b = sid, a, a
        self.pull = None             
        self.plucked, self.power = -10.0, 0.0

    @property
    def midi(self):                   
        freq = 196 * 320 * SCALE / max(math.dist(self.a, self.b), 1)
        freq = min(max(freq, 82.41), 659.26)
        return round(69 + 12 * math.log2(freq / 440))

    def project(self, p):
        """(u, d): u is 0..1 along the string, d is signed distance from it."""
        dx, dy = self.b[0] - self.a[0], self.b[1] - self.a[1]
        px, py = p[0] - self.a[0], p[1] - self.a[1]
        length = math.hypot(dx, dy) or 1e-9
        return (px * dx + py * dy) / length ** 2, (py * dx - px * dy) / length


class Guitar:
    """All gestures. Each hand (or the mouse) reports here with its own id."""

    def __init__(self):
        self.strings, self.next_id = [], 1
        self.drag = {}       
        self.hold = {}     
        self.prev = {}      
        self.quiet = {}    
        self.tap = {}       
        self.sparks = []   
    def pluck(self, s, strength, now):
        strength = min(max(strength, 0.3), 1.0)
        s.plucked, s.power = now, strength
        play(s.id, s.midi, strength)
        for _ in range(int(30 * strength)):
            u, angle = random.random(), random.uniform(0, 2 * math.pi)
            speed = random.uniform(40, 220) * SCALE
            self.sparks.append([s.a[0] + (s.b[0] - s.a[0]) * u, s.a[1] + (s.b[1] - s.a[1]) * u,
                                speed * math.cos(angle), speed * math.sin(angle), now, color_of(s)])

    def remove(self, s):
        self.strings.remove(s)
        stop(s.id)

    def find(self, p):
        for s in reversed(self.strings):           
            for end in ("a", "b"):
                if math.dist(p, getattr(s, end)) <= GRAB_END * SCALE:
                    return s, end
        for s in reversed(self.strings):
            u, d = s.project(p)
            if 0 <= u <= 1 and abs(d) <= GRAB_BODY * SCALE:
                return s, "body"
        return None, None

    def pinch(self, hand, p, now):
        """p is the point between thumb and index finger."""
        self.release_hold(hand)
        self.prev.pop(hand, None)
        act = self.drag.get(hand)
        if act is None:                              
            chosen = button_at(p)
            if chosen is not None:
                select(chosen)
                self.drag[hand] = {"s": None, "part": "none"}
                return
            s, part = self.find(p)
            if s and any(x["s"] is s for x in self.drag.values()):
                s, part = None, "none"                
            elif s and now - self.tap.get(s.id, -10) <= DOUBLE_PINCH:
                self.remove(s)                       
                s, part = None, "none"
            elif s is None:
                s, part = String(self.next_id, p), "new"
                self.next_id += 1
                self.strings.append(s)
            self.drag[hand] = {"s": s, "part": part, "start": p, "time": now,
                               "a": s and s.a, "b": s and s.b, "moved": 0}
            return
        s = act["s"]
        if s is None or s not in self.strings:
            return
        act["moved"] = max(act["moved"], math.dist(p, act["start"]))
        if act["part"] == "new":
            s.b = p
        elif act["part"] in ("a", "b"):
            setattr(s, act["part"], p)
        else:
            dx, dy = p[0] - act["start"][0], p[1] - act["start"][1]
            s.a = (act["a"][0] + dx, act["a"][1] + dy)
            s.b = (act["b"][0] + dx, act["b"][1] + dy)

    def unpinch(self, hand, now):
        act = self.drag.pop(hand, None)
        if not act or act["s"] not in self.strings:
            return
        s = act["s"]
        self.quiet[hand] = now + 0.3                 
        if math.dist(s.a, s.b) < MIN_LENGTH * SCALE:
            if act["part"] == "new":
                self.strings.remove(s)
                return
            s.a, s.b = act["a"], act["b"]
        if act["part"] != "new" and now - act["time"] < 0.5 and act["moved"] < 25 * SCALE:
            self.tap[s.id] = now                     
        else:
            self.pluck(s, 0.6, now)                

    def finger(self, hand, p, now):
        """p is the index fingertip while the hand is not pinching."""
        prev, self.prev[hand] = self.prev.get(hand), p
        if hand in self.hold:                     
            s, side, deepest = self.hold[hand]
            u, d = s.project(p)
            depth = d * side
            deepest = max(deepest, depth)
            if (depth >= MAX_PULL * SCALE or depth < deepest - 10 * SCALE or depth <= 0
                    or not 0 <= u <= 1 or s not in self.strings):
                self.release_hold(hand)
                self.pluck(s, deepest / (MAX_PULL * SCALE), now)
            else:
                s.pull, self.hold[hand] = p, (s, side, deepest)
            return
        if prev is None or now < self.quiet.get(hand, 0):
            return
        for s in self.strings:
            _, d0 = s.project(prev)
            u, d1 = s.project(p)
            if (d0 < 0) == (d1 < 0) or not 0.03 <= u <= 0.97 or s.pull:
                continue
            if abs(d1) >= MAX_PULL * SCALE:                  
                self.pluck(s, abs(d1 - d0) / (120 * SCALE), now)
            else:                                    
                s.pull = p
                self.hold[hand] = (s, 1 if d1 >= 0 else -1, abs(d1))
                return

    def release_hold(self, hand):
        if hand in self.hold:
            self.hold.pop(hand)[0].pull = None

    def forget(self, hand, now):
        self.unpinch(hand, now)
        self.release_hold(hand)
        self.prev.pop(hand, None)

    def clear(self):
        for s in list(self.strings):
            self.remove(s)
        self.drag.clear()
        self.hold.clear()



NEON = [(255, 255, 0), (255, 0, 255), (20, 255, 57), (0, 140, 255),
        (255, 60, 150), (0, 255, 255)]      
screen_width = 640


def color_of(s):
    return NEON[s.id % len(NEON)]


def select(i):
    global instrument
    instrument = i


def button_box(i):
    width = screen_width / len(INSTRUMENTS)
    return int(i * width + 8), int(12 * SCALE), int((i + 1) * width - 8), int(52 * SCALE)


def button_at(p):
    for i in range(len(INSTRUMENTS)):
        x0, y0, x1, y1 = button_box(i)
        if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
            return i
    return None


def path_of(s, now):
    a, b = np.array(s.a, float), np.array(s.b, float)
    if s.pull:                                       
        return np.array([a, s.pull, b]).astype(np.int32)
    age = now - s.plucked
    u = np.linspace(0, 1, 60)
    d = b - a
    normal = np.array([-d[1], d[0]]) / (np.linalg.norm(d) or 1)
    wave = (22 * SCALE * s.power * math.exp(-2.5 * age) * math.cos(55 * age)
            * np.sin(math.pi * u))
    return (a + np.outer(u, d) + np.outer(wave, normal)).astype(np.int32)


def draw(frame, guitar, now, hands=()):
    h, w = frame.shape[:2]
    glow = np.zeros((h // 6, w // 6, 3), np.uint8)    
    paths = [(s, path_of(s, now), color_of(s)) for s in guitar.strings]
    for s, pts, color in paths:
        energy = math.exp(-3 * max(now - s.plucked, 0))
        cv2.polylines(glow, [pts // 6], False, color, int(3 + 6 * energy * SCALE), cv2.LINE_AA)
        for end in (s.a, s.b):
            cv2.circle(glow, (int(end[0]) // 6, int(end[1]) // 6), int(4 * SCALE), color, -1)
    for points, pinching in hands:
        tip = (points[4] + points[8]) / 2 if pinching else points[8]
        cv2.circle(glow, (int(tip[0]) // 6, int(tip[1]) // 6), int(6 * SCALE),
                   (20, 255, 57) if pinching else (255, 255, 0), 2)
        for i, j in BONES:
            cv2.line(glow, (int(points[i][0]) // 6, int(points[i][1]) // 6),
                     (int(points[j][0]) // 6, int(points[j][1]) // 6), (255, 180, 0), 1)
    guitar.sparks = [p for p in guitar.sparks if now - p[4] < 0.7]
    sparks = []
    for x, y, vx, vy, born, color in guitar.sparks:
        age = now - born
        point = (int(x + vx * age), int(y + vy * age))
        sparks.append((point, max(1, int(4 * SCALE * (1 - age / 0.7))), color))
        cv2.circle(glow, (point[0] // 6, point[1] // 6), 2, color, -1)
    for i, name in enumerate(INSTRUMENTS):
        x0, y0, x1, y1 = button_box(i)
        cv2.rectangle(glow, (x0 // 6, y0 // 6), (x1 // 6, y1 // 6), NEON[i],
                      -1 if i == instrument else 1)

    glow = cv2.GaussianBlur(glow, (0, 0), 2 * SCALE)
    cv2.add(frame, cv2.resize(cv2.convertScaleAbs(glow, alpha=1.8), (w, h)), frame)

    for s, pts, color in paths:                     
        cv2.polylines(frame, [pts], False, color, int(5 * SCALE), cv2.LINE_AA)
        cv2.polylines(frame, [pts], False, (255, 255, 255), max(1, int(1.5 * SCALE)), cv2.LINE_AA)
        for end in (s.a, s.b):
            centre = (int(end[0]), int(end[1]))
            cv2.circle(frame, centre, int(9 * SCALE), color, 2, cv2.LINE_AA)
            cv2.circle(frame, centre, int(4 * SCALE), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(frame, f"{NAMES[s.midi % 12]}{s.midi // 12 - 1}",
                    (int(s.b[0] + 14 * SCALE), int(s.b[1])), cv2.FONT_HERSHEY_DUPLEX,
                    0.6 * SCALE, color, 1, cv2.LINE_AA)
    for point, radius, color in sparks:
        cv2.circle(frame, point, radius, color, -1, cv2.LINE_AA)
    for points, pinching in hands:
        for i in (4, 8):
            cv2.circle(frame, (int(points[i][0]), int(points[i][1])), int(6 * SCALE),
                       (255, 255, 255), -1, cv2.LINE_AA)
    for i, name in enumerate(INSTRUMENTS):
        x0, y0, x1, y1 = button_box(i)
        cv2.rectangle(frame, (x0, y0), (x1, y1), NEON[i], 2, cv2.LINE_AA)
        font, size = cv2.FONT_HERSHEY_DUPLEX, 0.45 * SCALE
        (tw, th), _ = cv2.getTextSize(name, font, size, 1)
        cv2.putText(frame, name, ((x0 + x1 - tw) // 2, (y0 + y1 + th) // 2), font, size,
                    (0, 0, 0) if i == instrument else (255, 255, 255), 1, cv2.LINE_AA)



class Hand:
    """Smooths one hand and decides whether it is pinching."""

    def __init__(self, points, now):
        self.points, self.seen = points, now
        self.pinching, self.count, self.ratio = False, 0, 1.0

    def update(self, points, now):
        self.points = 0.4 * self.points + 0.6 * points
        self.seen = now
        palm = np.linalg.norm(self.points[0] - self.points[9]) or 1
        self.ratio = np.linalg.norm(self.points[4] - self.points[8]) / palm
        wants = self.ratio < (0.45 if self.pinching else 0.28)
        self.count = self.count + 1 if wants != self.pinching else 0
        if self.count >= 2:                          
            self.pinching, self.count = wants, 0


BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
         (18, 19), (19, 20), (0, 17)]


def screen_size():
    if sys.platform == "win32":                   
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    root = tkinter.Tk()
    root.withdraw()
    size = root.winfo_screenwidth(), root.winfo_screenheight()
    root.destroy()
    return size


def fill_screen(frame, width, height):
    """Scale the camera picture to cover the screen without stretching it."""
    h, w = frame.shape[:2]
    zoom = max(width / w, height / h)
    big = cv2.resize(frame, (math.ceil(w * zoom), math.ceil(h * zoom)))
    x, y = (big.shape[1] - width) // 2, (big.shape[0] - height) // 2
    return big[y:y + height, x:x + width]


def as_point(xy):
    return (float(xy[0]), float(xy[1]))


def main():
    global SCALE, screen_width, echo_on
    if not MODEL.exists():
        print("Downloading hand model (first run only)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL)

    width, height = screen_size()
    screen_width, SCALE = width, height / 480

    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not camera.isOpened():
        print("No camera found. Use the mouse instead.")

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_hands=2)

    guitar = Guitar()

    def on_mouse(event, x, y, flags, param):
        now = time.monotonic()
        down = event == cv2.EVENT_LBUTTONDOWN or (
            event != cv2.EVENT_LBUTTONUP and flags & cv2.EVENT_FLAG_LBUTTON)
        if down:
            guitar.pinch("mouse", (x, y), now)
        elif event == cv2.EVENT_LBUTTONUP:
            guitar.unpinch("mouse", now)
        elif event == cv2.EVENT_MOUSEMOVE:
            guitar.finger("mouse", (x, y), now)

    fullscreen = True
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback(WINDOW, on_mouse)

    hands, next_hand, last_ms = {}, 0, 0
    stream = sd.OutputStream(samplerate=SR, channels=1, blocksize=256,
                             dtype="float32", callback=audio_callback)

    with stream, vision.HandLandmarker.create_from_options(options) as tracker:
        while True:
            ok, frame = camera.read()
            now = time.monotonic()
            if ok:
                frame = fill_screen(cv2.flip(frame, 1), width, height)  
                last_ms = max(last_ms + 1, int(now * 1000))
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(cv2.resize(frame, (640, 640 * height // width)),
                                                   cv2.COLOR_BGR2RGB))
                result = tracker.detect_for_video(image, last_ms)
                free = set(hands)
                for lm in result.hand_landmarks:
                    points = np.array([(p.x * width, p.y * height) for p in lm])
                    
                    key = min(free, default=None,
                              key=lambda k: np.linalg.norm(hands[k].points[0] - points[0]))
                    if key is None or np.linalg.norm(hands[key].points[0] - points[0]) > 200 * SCALE:
                        next_hand += 1
                        key = next_hand
                        hands[key] = Hand(points, now)
                    free.discard(key)
                    hand = hands[key]
                    hand.update(points, now)
                    thumb, index = hand.points[4], hand.points[8]
                    if hand.pinching:
                        guitar.pinch(key, as_point((thumb + index) / 2), now)
                    else:
                        guitar.unpinch(key, now)
                        if hand.ratio > 0.55:        
                            guitar.finger(key, as_point(index), now)
                        else:                         
                            guitar.release_hold(key)
                            guitar.prev.pop(key, None)
            else:
                frame = np.zeros((height, width, 3), np.uint8)

            for key in [k for k, hd in hands.items() if now - hd.seen > 0.3]:
                guitar.forget(key, now)
                del hands[key]

            if ok:
                frame = cv2.convertScaleAbs(frame, alpha=0.4)   
            draw(frame, guitar, now, [(hd.points, hd.pinching) for hd in hands.values()])
            cv2.putText(frame, "Pinch+drag: new string | Double pinch: delete | E: echo | Q: quit",
                        (10, height - int(12 * SCALE)), cv2.FONT_HERSHEY_DUPLEX, 0.45 * SCALE,
                        (255, 255, 0), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1 if ok else 15) & 0xFF
            if key == ord("c"):
                guitar.clear()
            if key == ord("e"):
                echo_on = not echo_on
            if ord("1") <= key <= ord("6"):
                select(key - ord("1"))
            if key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
