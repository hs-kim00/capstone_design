# face_intensity_class.py
import mediapipe as mp
import numpy as np

class IntensityAnalyzer:
    def __init__(self, face_mesh, au_landmark_indices):
        self.face_mesh = face_mesh
        self.au_landmark_indices = au_landmark_indices
        
        self.reference_distance = None
        self.reference_distance_mouth = None
        self.reference_distance_mouthall = None
        self.thresholds_dict = {
        "AU1": [(0.04, 1), (0.05, 2), (0.06, 3), (0.07, 4), (float('inf'), 5)],
        "AU4": [(-0.055, 1), (-0.06, 2), (-0.065, 3), (-0.07, 4), (float('-inf'), 5)],
        "AU5": [(float('inf'), 5)],
        "AU12":[(0.08, 1), (0.09, 2), (0.1, 3), (0.11, 4), (float('inf'), 5)],
        "AU15":[(-0.09, 1), (-0.1, 2), (-0.11, 3), (-0.12, 4), (float('-inf'), 5)],
        "AU25":[(float('inf'), 5)]
        }

    def eye_intensity_calc(self, main1, main2, std1, std2, face_landmarks):
        left = (face_landmarks[std1].y - face_landmarks[main1].y) / self.reference_distance
        right = (face_landmarks[std2].y - face_landmarks[main2].y) / self.reference_distance
        return left, right

    def mouth_intensity_calc(self, main1, main2, std1, std2, face_landmarks):
        std = (face_landmarks[std2].y + face_landmarks[std1].y) / 2
        left = (std - face_landmarks[main1].y) / self.reference_distance_mouth
        right = (std - face_landmarks[main2].y) / self.reference_distance_mouth
        return left, right

    def mouth2_intensity_calc(self, main1, std1, face_landmarks):
        intensity = (face_landmarks[std1].y - face_landmarks[main1].y) / self.reference_distance_mouthall
        return intensity

    def intensity_analysis(self, landmark_info, preds):
        face_landmarks = landmark_info
        face_preds = preds.flatten()

        def get_score(value, thresholds, minus):
            if not minus:
                for threshold, score in thresholds:
                    if value < threshold:
                        return score
            else:
                for threshold, score in thresholds:
                    if value > threshold:
                        return score
            return thresholds[-1][1]

        if 1 in face_preds[0:3]:
            self.reference_distance = np.linalg.norm(
                np.array([face_landmarks[33].x, face_landmarks[33].y]) -
                np.array([face_landmarks[263].x, face_landmarks[263].y])
                )
        if 1 in face_preds[3:5]:
            self.reference_distance_mouth = np.linalg.norm(
                np.array([face_landmarks[61].x, face_landmarks[61].y]) -
                np.array([face_landmarks[291].x, face_landmarks[291].y])
                )
        if face_preds[5] == 1:
            self.reference_distance_mouthall = np.linalg.norm(
                np.array([face_landmarks[4].x, face_landmarks[4].y]) -
                np.array([face_landmarks[152].x, face_landmarks[152].y])
                )
        
        au_labels = list(self.au_landmark_indices.keys())
        intensity_scores = []
        for i, pred in enumerate(face_preds):
            if pred == 1:
                au_label = au_labels[i]
                au = self.au_landmark_indices[au_label]
                minus = False

                if au_label in ["AU1", "AU4", "AU5"]:
                    eye_left, eye_right = self.eye_intensity_calc(au[0], au[1], au[2], au[3], face_landmarks)
                    thresholds = self.thresholds_dict[au_label]
                    if au_label == "AU4":
                        minus = True
                    left_score = get_score(eye_left, thresholds, minus)
                    right_score = get_score(eye_right, thresholds, minus)
                    intensity_scores.append(max(left_score, right_score))

                elif au_label in ["AU12", "AU15"]:
                    mouth_left, mouth_right = self.mouth_intensity_calc(au[0], au[1], au[2], au[3], face_landmarks)
                    thresholds = self.thresholds_dict[au_label]
                    if au_label == "AU15":
                        minus = True
                    left_score = get_score(mouth_left, thresholds, minus)
                    right_score = get_score(mouth_right, thresholds, minus)
                    intensity_scores.append(max(left_score, right_score))

                elif au_label == "AU25":
                    mouth_distance = self.mouth2_intensity_calc(au[0], au[1], face_landmarks)
                    thresholds = self.thresholds_dict[au_label]
                    mouth_score = get_score(mouth_distance, thresholds, minus)
                    intensity_scores.append(mouth_score)
                    
                else:
                    raise ValueError("Invalid AU type.")
            else:
                intensity_scores.append(0)
                
        return intensity_scores   
    
    def re_intensity_analysis(self, landmark_info):
        face_landmarks = landmark_info
        initial_reference_distance = np.linalg.norm(
                np.array([face_landmarks[33].x, face_landmarks[33].y]) -
                np.array([face_landmarks[263].x, face_landmarks[263].y])
                )
        
        au = self.au_landmark_indices['AU5']

        left = (face_landmarks[au[2]].y - face_landmarks[au[0]].y) / initial_reference_distance
        right = (face_landmarks[au[3]].y - face_landmarks[au[1]].y) / initial_reference_distance

        return left, right