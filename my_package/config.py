import os
import sys

def resource_path(relative_path):
    """PyInstaller로 빌드된 실행 파일이 리소스를 찾을 수 있도록 경로를 처리합니다."""
    
    if getattr(sys, 'frozen', False):  # PyInstaller로 빌드된 실행 파일일 경우
        base_path = sys._MEIPASS  # PyInstaller에서 제공하는 임시 디렉토리 경로
    else:
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 개발 중일 경우, 현재 파일 경로

    return os.path.join(base_path, relative_path)


# 예시: 데이터 파일들이 프로젝트 루트 아래 data 폴더에 있는 경우
DLIB_PREDICTOR_PATH = resource_path(os.path.join("data", "shape_predictor_68_face_landmarks.dat"))
FACE_MODEL_PATH = resource_path(os.path.join("data", "best_model2.pth"))

# 예시: audio_file, captured_frames 폴더가 프로젝트 루트 아래에 있는 경우
AUDIO_SAVE_PATH = resource_path("audio_file")
CAPTURED_FRAMES_PATH = resource_path("captured_frames")

FFMPEG_PATH = resource_path(os.path.join("data", "bin", "ffmpeg.exe"))  # ffmpeg 경로 설정
