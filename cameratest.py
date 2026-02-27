import os
import cv2
import numpy as np
import time
import threading
from datetime import datetime


RTSP_URL = "rtsp://camera:outdoor1@192.168.1.2:554/stream1"
KNOWN_FACES_DIR = "known_faces"
UNKNOWN_FACES_DIR = "unknown_faces"
MODELS_DIR = "models"
FACE_SIZE = (200, 200)
CONFIDENCE_THRESHOLD = 95.0
UNKNOWN_SAVE_COOLDOWN = 5.0  # seconds between saving unknown faces
YUNET_CONFIDENCE = 0.6  # YuNet detection threshold
YUNET_NMS = 0.3  # non-max suppression threshold


class LatestFrameCapture:
	def __init__(self, url):
		self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
		if not self.cap.isOpened():
			self.cap = cv2.VideoCapture(url)

		self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
		self.lock = threading.Lock()
		self.latest_frame = None
		self.running = False
		self.reader_thread = None

	def is_opened(self):
		return self.cap.isOpened()

	def start(self):
		self.running = True
		self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
		self.reader_thread.start()

	def _reader_loop(self):
		while self.running:
			ok, frame = self.cap.read()
			if not ok:
				time.sleep(0.01)
				continue
			with self.lock:
				self.latest_frame = frame

	def read_latest(self):
		with self.lock:
			if self.latest_frame is None:
				return False, None
			return True, self.latest_frame.copy()

	def release(self):
		self.running = False
		if self.reader_thread is not None:
			self.reader_thread.join(timeout=1.0)
		self.cap.release()


def detect_faces_yunet(frame, detector):
	"""Detect faces using YuNet. Returns list of (x, y, w, h, conf) tuples."""
	h, w = frame.shape[:2]
	detector.setInputSize((w, h))
	_, raw = detector.detect(frame)
	faces = []
	if raw is not None:
		for det in raw:
			x1, y1, fw, fh = int(det[0]), int(det[1]), int(det[2]), int(det[3])
			conf = float(det[-1])
			x1 = max(0, x1)
			y1 = max(0, y1)
			fw = min(fw, w - x1)
			fh = min(fh, h - y1)
			if fw > 10 and fh > 10:
				faces.append((x1, y1, fw, fh, conf))
	return faces


def detect_first_face_haar(gray_image, face_cascade):
	"""Haar-based detection used only for loading training images."""
	faces = face_cascade.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
	if len(faces) == 0:
		return None
	x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
	return gray_image[y:y + h, x:x + w]


def prepare_face(face_roi):
	face = cv2.resize(face_roi, FACE_SIZE)
	face = cv2.equalizeHist(face)
	return face


TRAIN_SAMPLES = 100


def capture_training_faces_from_stream(cap, face_detector):
	"""Capture face samples from the live RTSP stream for training."""
	name = input("Enter your name (will be used as label): ").strip()
	if not name:
		print("No name entered, cancelled.")
		return False

	os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

	window = "Training - stand in front of the camera"
	cv2.namedWindow(window, cv2.WINDOW_NORMAL)
	saved = 0
	frame_count = 0

	print(f"Capturing {TRAIN_SAMPLES} face samples for '{name}'...")
	print("Stand in front of the camera and move your head slightly. Press Esc to cancel.")

	while saved < TRAIN_SAMPLES:
		ok, frame = cap.read_latest()
		if not ok:
			time.sleep(0.01)
			continue

		frame_count += 1
		faces = detect_faces_yunet(frame, face_detector)

		for (x, y, w, h, conf) in faces:
			cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

			# Save every 3rd frame to get more pose variation
			if frame_count % 3 == 0 and saved < TRAIN_SAMPLES:
				face_img = frame[y:y + h, x:x + w]
				file_name = f"{name}_{saved + 1:02d}.jpg"
				file_path = os.path.join(KNOWN_FACES_DIR, file_name)
				cv2.imwrite(file_path, face_img)
				saved += 1
				break  # one face per frame

		status = f"Captured: {saved}/{TRAIN_SAMPLES}"
		cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
		cv2.imshow(window, frame)

		if cv2.waitKey(1) & 0xFF == 27:
			print("Training cancelled.")
			break

	cv2.destroyWindow(window)

	if saved > 0:
		print(f"Saved {saved} face sample(s) for '{name}' in ./{KNOWN_FACES_DIR}/")
		return True
	return False


def build_recognizer(face_cascade):
	"""Load faces and build a fresh LBPH recognizer. Returns (recognizer, label_to_name)."""
	training_faces, training_labels, label_to_name = load_known_faces(face_cascade)
	if training_faces:
		recognizer = cv2.face.LBPHFaceRecognizer_create()
		recognizer.train(training_faces, np.array(training_labels, dtype=np.int32))
		print(f"Trained on {len(training_faces)} face sample(s).")
		return recognizer, label_to_name
	print("No known faces to train on.")
	return None, {}

import re


def strip_sample_number(filename):
	"""Remove trailing _01, _02 etc. from filename to get the person name."""
	name = os.path.splitext(filename)[0]
	name = re.sub(r'_\d+$', '', name)
	return name


def load_known_faces(face_cascade):
	os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

	label_to_name = {}
	name_to_label = {}
	training_faces = []
	training_labels = []

	for file_name in sorted(os.listdir(KNOWN_FACES_DIR)):
		file_path = os.path.join(KNOWN_FACES_DIR, file_name)
		if not os.path.isfile(file_path):
			continue

		image = cv2.imread(file_path)
		if image is None:
			continue

		gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

		# Try Haar detection first; if it fails, use the whole image as a face crop
		face_roi = detect_first_face_haar(gray, face_cascade)
		if face_roi is None:
			face_roi = gray  # already a cropped face from training

		name = strip_sample_number(file_name)
		if name not in name_to_label:
			label = len(name_to_label)
			name_to_label[name] = label
			label_to_name[label] = name
		else:
			label = name_to_label[name]

		training_faces.append(prepare_face(face_roi))
		training_labels.append(label)

	return training_faces, training_labels, label_to_name


def main() -> None:
	os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
		"rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0"
	)
	face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

	# Load YuNet face detector
	yunet_model = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
	if not os.path.isfile(yunet_model):
		print("YuNet model not found in ./models/")
		return
	face_detector = cv2.FaceDetectorYN.create(
		yunet_model, "", (320, 320),
		score_threshold=YUNET_CONFIDENCE,
		nms_threshold=YUNET_NMS,
	)
	print("YuNet face detector loaded.")

	has_recognizer = hasattr(cv2, "face") and hasattr(cv2.face, "LBPHFaceRecognizer_create")
	if not has_recognizer:
		print("OpenCV face recognizer is unavailable. Install opencv-contrib-python.")

	recognizer, label_to_name = (None, {})
	if has_recognizer:
		recognizer, label_to_name = build_recognizer(face_cascade)
		if recognizer is None:
			print("No known faces found. Starting training from the camera...")
			# Open stream early for initial training
			init_cap = LatestFrameCapture(RTSP_URL)
			if init_cap.is_opened():
				init_cap.start()
				time.sleep(1)  # let a few frames buffer
				if capture_training_faces_from_stream(init_cap, face_detector):
					recognizer, label_to_name = build_recognizer(face_cascade)
				init_cap.release()
			if recognizer is None:
				print("No faces trained. You can still press 't' later to train.")

	cap = LatestFrameCapture(RTSP_URL)

	if not cap.is_opened():
		print("Could not open RTSP stream.")
		print(f"URL: {RTSP_URL}")
		return

	cap.start()

	window_name = "RTSP Stream"
	cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
	print("Streaming... Press 't' to train | 'q'/Esc to quit.")
	last_unknown_save = 0.0

	while True:
		ok, frame = cap.read_latest()
		if not ok:
			time.sleep(0.005)
			continue

		gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
		detections = detect_faces_yunet(frame, face_detector)

		# Show face count on screen
		cv2.putText(frame, f"Faces: {len(detections)}", (10, 30),
			cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

		for (x, y, w, h, det_conf) in detections:

			face_roi = gray[y:y + h, x:x + w]
			face_input = prepare_face(face_roi)

			is_known = False
			label_text = "UNKNOWN"
			if recognizer is not None:
				predicted_label, confidence = recognizer.predict(face_input)
				if confidence < CONFIDENCE_THRESHOLD and predicted_label in label_to_name:
					label_text = f"{label_to_name[predicted_label]} ({confidence:.1f})"
					is_known = True
				else:
					label_text = f"UNKNOWN ({confidence:.1f})"

			if is_known:
				color = (0, 255, 0)  # green
			else:
				color = (0, 0, 255)  # red
				# Save unknown face snapshot with cooldown
				now = time.time()
				if now - last_unknown_save >= UNKNOWN_SAVE_COOLDOWN:
					os.makedirs(UNKNOWN_FACES_DIR, exist_ok=True)
					timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
					save_path = os.path.join(UNKNOWN_FACES_DIR, f"unknown_{timestamp}.jpg")
					face_crop = frame[y:y + h, x:x + w]
					cv2.imwrite(save_path, face_crop)
					print(f"Unknown face saved: {save_path}")
					last_unknown_save = now

			cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
			cv2.putText(frame, label_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

		cv2.imshow(window_name, frame)
		key = cv2.waitKey(1) & 0xFF
		if key in (ord("q"), 27):
			break
		if key == ord("t") and has_recognizer:
			if capture_training_faces_from_stream(cap, face_detector):
				recognizer, label_to_name = build_recognizer(face_cascade)
			cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
			print("Resumed RTSP stream.")

	cap.release()
	cv2.destroyAllWindows()


if __name__ == "__main__":
	main()
