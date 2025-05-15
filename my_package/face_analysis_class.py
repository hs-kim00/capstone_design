#face analysis class
import cv2
import mediapipe as mp
import dlib
import numpy as np
import tkinter as tk
import torch
import torch.nn as nn
from PIL import Image
from efficientnet_pytorch import EfficientNet
from torchvision import transforms
from tkinter import messagebox
import os
from PIL import Image, ImageTk
from .face_intensity_class import IntensityAnalyzer
from .config import DLIB_PREDICTOR_PATH, FACE_MODEL_PATH, CAPTURED_FRAMES_PATH

class AUEfficientNet(torch.nn.Module):
    def __init__(self):
        super(AUEfficientNet, self).__init__()
        self.model = EfficientNet.from_pretrained("efficientnet-b0")
        in_features = self.model._fc.in_features
        self.model._fc = torch.nn.Linear(in_features, 6)  # 6개의 AU 예측

    def forward(self, x):
        return self.model(x)

class FaceAnalyzer:
    def __init__(self, device="cpu", target_size=224):

        dlib_predictor_path = DLIB_PREDICTOR_PATH
        face_model_path = FACE_MODEL_PATH

        # dlib 초기화
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(dlib_predictor_path)
        
        # Mediapipe Face Mesh 초기화
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True
        )
        
        # EfficientNet 기반 AU 모델 초기화 (모듈 레벨 AUModel 사용)
        self.device = torch.device(device)
        self.model = AUEfficientNet().to(self.device)  # AUModel을 모듈 레벨에서 불러옴
        self.model.load_state_dict(torch.load(face_model_path, map_location=self.device), strict=True)
        self.model.eval()
        
        # 전처리 파이프라인
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        self.target_size = target_size
        
        # AU 랜드마크 인덱스 (필요에 따라 조정)
        self.au_landmark_indices = {
            'AU1': [65, 295, 53, 283],
            'AU4': [55, 285, 53, 283],
            'AU5': [159, 386, 145, 374],
            'AU12': [61, 291, 12, 14],
            'AU15': [61, 291, 12, 14],
            'AU25': [12, 14]
        }
        self.intensity_analyzer = IntensityAnalyzer(self.face_mesh, self.au_landmark_indices)
        
    def align_and_crop_face(self, image):
        """dlib를 사용하여 얼굴을 검출, 회전, crop하고 target_size로 리사이즈 및 패딩합니다."""
        # image: BGR 형식
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 얼굴 검출
        faces = self.detector(image_rgb)
        if len(faces) == 0:
            return None
        
        # 첫 번째 얼굴 선택
        face = faces[0]
        x, y, w, h = face.left(), face.top(), face.width(), face.height()
        
        # dlib 랜드마크 검출 (68점)
        landmarks = self.predictor(image_rgb, face)
        left_eye = np.array([landmarks.part(36).x, landmarks.part(36).y])
        right_eye = np.array([landmarks.part(45).x, landmarks.part(45).y])
        
        # 눈 중심 및 기울기 계산
        eye_center = ((left_eye + right_eye) // 2)
        eye_center = tuple(map(int, eye_center))
        delta_x = right_eye[0] - left_eye[0]
        delta_y = right_eye[1] - left_eye[1]
        angle = np.degrees(np.arctan2(delta_y, delta_x))
        
        # 눈 중심을 기준으로 이미지 회전
        rotation_matrix = cv2.getRotationMatrix2D(eye_center, angle, 1)
        rotated_image = cv2.warpAffine(image_rgb, rotation_matrix, (image.shape[1], image.shape[0]))
        
        # 원래 얼굴 영역의 네 모서리 좌표 생성
        pts = np.array([[x, y], [x+w, y], [x, y+h], [x+w, y+h]], dtype=np.float32)
        # 회전 행렬을 적용하여 좌표 변환
        pts_rotated = cv2.transform(np.array([pts]), rotation_matrix)[0]
        # 회전된 좌표에서 bounding rectangle 계산
        x_new, y_new, w_new, h_new = cv2.boundingRect(pts_rotated)
        # 확장할 비율 (예: 1.2배 크기)
        scale_factor = 1.2
        w_new = int(w_new * scale_factor)
        h_new = int(h_new * scale_factor)

        # 중심 좌표 유지하면서 크기 확장
        x_new = max(0, x_new - (w_new - w) // 2)
        y_new = max(0, y_new - (h_new - h) // 2)
        
        # 회전된 이미지에서 새 bounding box로 얼굴 영역 추출
        face_image = rotated_image[y_new:y_new+h_new, x_new:x_new+w_new]
        if face_image.size == 0:
            print("얼굴 영역 추출에 실패")
            return None
        
        # 얼굴 리사이즈 (비율 유지)
        (h_face, w_face, _) = face_image.shape
        scale = self.target_size / max(h_face, w_face)
        new_h, new_w = int(h_face * scale), int(w_face * scale)
        face_image = cv2.resize(face_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # 패딩 추가 (검은색 배경)
        delta_w = self.target_size - new_w
        delta_h = self.target_size - new_h
        top = delta_h // 2
        bottom = delta_h - top
        left_pad = delta_w // 2
        right_pad = delta_w - left_pad
        face_image = cv2.copyMakeBorder(face_image, top, bottom, left_pad, right_pad,
                                        cv2.BORDER_CONSTANT, value=[0, 0, 0])
        
        # 최종적으로 BGR 형식으로 변환
        face_image = cv2.cvtColor(face_image, cv2.COLOR_RGB2BGR)
        return face_image
    
    def draw_au_landmarks(self, face_img, landmarks):
        """crop된 얼굴 이미지 위에 Mediapipe로 검출한 랜드마크를 그립니다."""
        h, w, _ = face_img.shape
        for indices in self.au_landmark_indices.values():
            for idx in indices:
                x = int(landmarks[idx].x * w)
                y = int(landmarks[idx].y * h)
                cv2.circle(face_img, (x, y), 3, (0, 0, 255), -1)
        return face_img
    
    
    def predict_au(self, face_crop):
        """crop된 얼굴 이미지로 AU 모델 예측을 수행합니다."""
        face_crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        face_pil = Image.fromarray(face_crop_rgb)
        image_tensor = self.transform(face_pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
        return preds.cpu().numpy(), probs.cpu().numpy()
    
    def intensity_analysis(self, preds, landmark_info):
        face_intensity=[]
        if preds is not None:
            face_intensity = self.intensity_analyzer.intensity_analysis(landmark_info, preds)
                
        return face_intensity

    def settingImgAnalysis(self, initial_frame):
        initial_face_crop = self.align_and_crop_face(initial_frame)

        # Mediapipe로 crop된 얼굴에서 랜드마크 검출
        results_face = self.face_mesh.process(cv2.cvtColor(initial_face_crop, cv2.COLOR_BGR2RGB))
        if results_face.multi_face_landmarks:
            initial_landmarks_face = results_face.multi_face_landmarks[0].landmark
            initial_face_crop_with_landmarks = self.draw_au_landmarks(initial_face_crop.copy(), initial_landmarks_face)
        else:
            initial_face_crop_with_landmarks = initial_face_crop
            landmarks_face = None  # 기본값으로 None 할당

        left, right = self.intensity_analyzer.re_intensity_analysis(initial_landmarks_face)

        return left, right

    def analyze(self, frame):
        """입력 프레임에서 얼굴 정렬, crop, AU 예측, 랜드마크 표시까지 수행하여 결과를 반환합니다."""
        face_crop = self.align_and_crop_face(frame)
        if face_crop is None:
            return None, None, None, None
        preds, probs = self.predict_au(face_crop)
        
        # Mediapipe로 crop된 얼굴에서 랜드마크 재검출 (선택사항)
        results_face = self.face_mesh.process(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
        if results_face.multi_face_landmarks:
            landmarks_face = results_face.multi_face_landmarks[0].landmark
            face_crop_with_landmarks = self.draw_au_landmarks(face_crop.copy(), landmarks_face)
        else:
            face_crop_with_landmarks = face_crop
            landmarks_face = None  # 기본값으로 None 할당

        return preds, probs, face_crop_with_landmarks, landmarks_face
    
    def mainFaceAnalysis(self, parent = None):
        cap = cv2.VideoCapture(0)
    
        if not cap.isOpened():
            messagebox.showinfo("에러", "웹캠을 열 수 없습니다.")
            return
        
        save_dir = CAPTURED_FRAMES_PATH
        os.makedirs(save_dir, exist_ok=True)  # 저장 폴더 생성

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            cv2.imshow("Webcam AU Prediction", frame)
            key = cv2.waitKey(1)

            # 'q' 키를 누르면 현재 프레임을 저장한 후 분석
            if key == ord('q'):
                img_path = os.path.join(save_dir, "captured.jpg")
                cv2.imwrite(img_path, frame)  # 프레임을 JPG로 저장

                # 저장된 이미지를 다시 불러와 분석
                captured_frame = cv2.imread(img_path)
                preds, _, crop, landmark_info = self.analyze(captured_frame)
                intensity = self.intensity_analysis(preds, landmark_info)
                intensity_score = 0
                for i in range(len(intensity)):
                    intensity_score += intensity[i]

                if preds is not None or crop is not None or landmark_info is not None:
                    final_window = tk.Toplevel(parent)
                    final_window.title("얼굴 분석 결과")
                    final_window.geometry("1000x600")

                    # 좌측 프레임
                    left_frame = tk.Frame(final_window, width=500, height=600)
                    left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

                    # 우측 프레임
                    right_frame = tk.Frame(final_window, width=500, height=600)
                    right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

                    # 좌측 프레임에 얼굴 이미지를 표시시
                    face_img_label = tk.Label(left_frame)
                    face_img_label.pack(fill="both", expand=True, pady=10)
                    au_text_label = tk.Label(right_frame, text="", font=("Arial", 12))
                    au_text_label.pack(side="top", fill="both", expand=True, pady=10)

                    # AU 결과를 문자열로 생성 (예: 0: Inactive, 1: Active)
                    au_labels = ['AU1', 'AU4', 'AU5', 'AU12', 'AU15', 'AU25']
                    results = {label: ("Active" if pred == 1 else "Inactive") 
                            for label, pred in zip(au_labels, preds.flatten())}
                    result_text = "\n".join([f"{label}: {status}" for label, status in results.items()])
                    result_text = result_text + "\n" + str(intensity_score) + "점"

                    # 얼굴 이미지를 PIL.ImageTk.PhotoImage로 변환
                    face_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(face_rgb)
                    img = img.resize((500, 500), Image.LANCZOS)
                    imgtk = ImageTk.PhotoImage(image=img)
                    face_img_label.config(image=imgtk)
                    face_img_label.image = imgtk  # 참조 유지
                    au_text_label.config(text=result_text)

                    # 결과 창이 닫힐 때까지 대기
                    final_window.wait_window()

                else:
                    messagebox.showinfo("에러", "얼굴을 제대로 추출하지 못했습니다.")
        
            if key == ord('a'):
                break

        cap.release()
        cv2.destroyAllWindows()
if __name__ == "__main__":
    faceAnalyzer = FaceAnalyzer()
    faceAnalyzer.mainFaceAnalysis()