# my_package/__init__.py
import os
"""
LieDetectionProject 패키지 초기화 파일

이 패키지에는 얼굴 분석, 음성 분석, 통합 분석 관련 모듈들이 포함되어 있습니다.
"""

from .face_analysis_class import FaceAnalyzer, AUEfficientNet
from .voice_analysis_class import VoiceAnalyzer
from .combined_class import CombinedAnalyzer
from .face_intensity_class import IntensityAnalyzer
from .config import DLIB_PREDICTOR_PATH, FACE_MODEL_PATH, AUDIO_SAVE_PATH, CAPTURED_FRAMES_PATH, FFMPEG_PATH

__version__ = "0.1.0"