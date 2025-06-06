# combined_class.py
import tkinter as tk
import tkinter.ttk
from tkinter import messagebox
import cv2
from PIL import Image, ImageTk
import os
import threading
import time
from math import ceil
from datetime import datetime
from .config import CAPTURED_FRAMES_PATH
# 아래 클래스들은 미리 구현된 FaceAnalyzer, VoiceAnalyzer, CombinedAnalyzer 기능을 사용한다고 가정합니다.
from .face_analysis_class import FaceAnalyzer
from .voice_analysis_class import VoiceAnalyzer

class CombinedAnalyzer:
    def __init__(self):
        # 모델 파일 경로 등은 상황에 맞게 수정합니다.
        self.face_analyzer = FaceAnalyzer(device="cpu", target_size=224)
        self.voice_analyzer = VoiceAnalyzer()
        self.image_save_path = CAPTURED_FRAMES_PATH  # 캡쳐된 이미지 저장 폴더
        os.makedirs(self.image_save_path, exist_ok=True)  # 폴더가 없으면 생성
        # 웹캠 관련 변수
        self.cap = None
        self.webcam_running = False
        self.auto_capture_thread = None  # 자동 캡처용 스레드
        self.captured_folder = None
        self.video_information = None

    def start_webcam(self, display_callback, entry_filename):
        """웹캠 피드를 시작하여 display_callback에 현재 프레임(ImageTk.PhotoImage)을 전달합니다."""
        answer = messagebox.askyesno(
            "초기 세팅 확인", 
            "분석을 진행하기에 앞서 이미 초기 세팅이 되어있다면 '예', 아니면 '아니오'를 누르시오."
        )

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("에러", "웹캠을 열 수 없습니다.")
            return
        
        self._update_webcam(display_callback)
        if answer:
            messagebox.showinfo("알림", "초기 세팅이 되어있으므로, 웹캠만 실행합니다.")
        else:
            # '아니오'를 선택하면 초기 이미지 캡쳐 진행 안내 후, 5초 카운트다운 후 캡쳐
            messagebox.showinfo("초기 이미지", "지금부터 초기 이미지 사진을 한 장 찍습니다.")
            # 화면에 카운트다운을 표시할 오버레이 라벨 생성 (display_callback의 부모 위젯 사용)
            countdown_label = tk.Label(display_callback.master, text="", font=("Arial", 30), bg="yellow")
            countdown_label.place(relx=0.5, rely=0.5, anchor="center")
            # 5초 카운트다운 시작 후 캡쳐
            self.countdown(countdown_label, entry_filename, 5)

    def countdown(self, countdown_label, entry_filename, count):
        """
        countdown_label에 카운트다운을 표시한 후, 0이 되면 캡쳐합니다.
        """
        if count > 0:
            countdown_label.config(text=str(count))
            # 1초 후에 다시 countdown 호출
            countdown_label.after(1000, lambda: self.countdown(countdown_label, entry_filename, count - 1))
        else:
            countdown_label.config(text="캡쳐!")
            # 0.5초 후에 오버레이 제거 후 캡쳐 실행
            countdown_label.after(500, lambda: (countdown_label.destroy(), self.capture_frame(entry_filename, manual="setting")))

    def _update_webcam(self, video_label):
        if self.cap:
            ret, frame = self.cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)
                imgtk = ImageTk.PhotoImage(image=img)
                # Label 위젯의 이미지를 업데이트:
                video_label.config(image=imgtk)
                video_label.image = imgtk  # 참조 유지 (GC 방지)
                self.current_frame = frame.copy()
            video_label.after(30, lambda: self._update_webcam(video_label))
        else:
            if self.cap:
                self.cap.release()

    def stop_webcam(self):
        if self.cap:
            self.cap.release()
            self.cap = None
    
    def capture_every_frame(self, filename):
        """1초마다 자동으로 프레임 캡처 (스레드 사용)"""
        if self.webcam_running:
            return  # 이미 실행 중이면 아무 작업도 하지 않음
        if not self.webcam_running:
            self.webcam_running = True
            self.auto_capture_thread = threading.Thread(target=lambda: self._auto_capture_loop(filename), daemon=True)
            self.auto_capture_thread.start()
    
    def _auto_capture_loop(self, filename):
        """자동 캡처 루프 (1초마다 실행)"""
        while self.webcam_running:
            self.capture_frame(filename, manual="auto")
            time.sleep(0.5)  # 1초마다 실행
    
    def stop_auto_capture(self):
        """자동 캡처 중지"""
        self.webcam_running = False
        if hasattr(self, "auto_capture_thread"):  # 스레드가 존재할 때만 join()
            self.auto_capture_thread.join()


    def capture_frame(self, filename = None, manual=None):
        """Shift-r을 통해 캡쳐한 프레임을 JPEG 파일로 저장"""
        if not hasattr(self, "current_frame") or self.current_frame is None:
            messagebox.showerror("오류", "캡쳐할 프레임이 없습니다.")
            return
        
        # 자동 캡처인지 수동 캡처인지에 따라 파일명 설정
        prefix = "manual_capture" if (manual=="manual") else "auto_capture" if (manual=="auto") else "setting_capture"

        # filename이 제공되지 않으면 기본 폴더 이름 사용
        if filename is None or filename.strip() == "":
            filename = "default"

        self.captured_folder = os.path.join(self.image_save_path, filename)
        os.makedirs(self.captured_folder, exist_ok=True)
        if prefix == "setting_capture":
            setting_folder = os.path.join(self.captured_folder, prefix)
            os.makedirs(setting_folder, exist_ok = True)

            # 저장할 파일 이름 설정
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_name = os.path.join(setting_folder, f"{prefix}_{timestamp}.jpg")

            # 이미지 저장
            success = cv2.imwrite(file_name, self.current_frame)
            if not success:
                print(f"이미지 저장 실패: {file_name}")
            else:
                print(f"이미지 저장 성공: {file_name}")
            self.video_information.config(text="캡쳐 완료"+ f"{file_name}에 저장되었습니다.")
        
        else:
            # 저장할 파일 이름 설정
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_name = os.path.join(self.captured_folder, f"{prefix}_{timestamp}.jpg")

            # 이미지 저장
            success = cv2.imwrite(file_name, self.current_frame)
            if not success:
                print(f"이미지 저장 실패: {file_name}")
            else:
                print(f"이미지 저장 성공: {file_name}")
            self.video_information.config(text="캡쳐 완료"+ f"{file_name}에 저장되었습니다.")

    def start_recording(self):
        """VoiceAnalyzer의 녹음 시작 함수 호출"""
        messagebox.showinfo("녹음 시작", "녹음이 시작되었습니다.")
        self.voice_analyzer.mainRecord("녹음 시작")

        
    def stop_recording_and_save(self, filename):
        """VoiceAnalyzer의 녹음 종료 후 저장 함수 호출"""
        self.voice_analyzer.mainRecord("녹음 종료", filename)
        messagebox.showinfo("녹음", "녹음이 종료되었습니다.")

    def run_final_analysis(self, entry_filename, parent):
        full_path = os.path.join(self.voice_analyzer.DEFAULT_SAVE_PATH, f"{entry_filename}.wav")
        self.captured_folder = os.path.join(self.image_save_path, entry_filename)
        setting_folder = os.path.join(self.captured_folder, "setting_capture")
        setting_image_file = os.path.join(setting_folder, os.listdir(setting_folder)[0])
        image_files = sorted([f for f in os.listdir(self.captured_folder) if f.endswith(".jpg")])

        setting_face = cv2.imread(setting_image_file)
        self.Au5LeftDistance, self.Au5RightDistance = self.face_analyzer.settingImgAnalysis(setting_face)

        if not image_files:
            messagebox.showerror("오류", "캡쳐된 얼굴 이미지가 없습니다.")
            return
        # 녹음 파일이 없으면 오류 출력
        if not os.path.exists(full_path):  # 파일이 없을 때 오류!
            messagebox.showerror("오류", "녹음 파일이 없습니다.")
            return

        # 아래는 본 얼굴에 대한 분석 알고리즘
        face_preds=[]; face_crops=[]; face_intensity=[]; face_scores=[]
        for file in image_files:
            file_path = os.path.join(self.captured_folder, file)

            face = cv2.imread(file_path)
            preds, _, crop, landmark_info = self.face_analyzer.analyze(face)
            
            # 반환된 값 중 하나라도 None인 경우 해당 파일 삭제
            if preds is None or crop is None or landmark_info is None:
                print(f"파일 {file}에서 얼굴 분석 실패, 삭제합니다.")
                os.remove(file_path)  # 해당 파일 삭제
                continue  # 파일을 건너뛰고 다음 파일로 넘어감

            preds = preds.flatten()
            if preds[2] == 0:
                AU5LeftDistance_2, AU5RightDistance_2 = self.face_analyzer.intensity_analyzer.re_intensity_analysis(landmark_info)
                if (AU5LeftDistance_2 >= self.Au5LeftDistance + 0.02) or (AU5RightDistance_2 >= self.Au5RightDistance + 0.02):
                    preds[2] = 1

            intensity = self.face_analyzer.intensity_analysis(preds, landmark_info)
            face_preds.append(preds)
            face_crops.append(crop)
            face_intensity.append(intensity)
        
        print(face_intensity)
        
        (mean_pitch, mean_intensity, jitter, shimmer, 
        pitchs, pitchs_cleaned, intensity_values, 
        recognized_text, temp_array, pause_percentage, cumulative_pause, voice_info) = self.voice_analyzer.mainRecord("분석", entry_filename)

        (result_pitch, result_intensity, result_jitter, 
        result_shimmer, result_pause, result_score) = self.voice_analyzer.calScore(mean_pitch, mean_intensity, jitter, shimmer, pause_percentage)
        
        # 최종 분석 결과를 보여줄 창 생성
        final_window = tk.Toplevel(parent)
        final_window.title("최종 분석 결과")
        final_window.geometry("1000x600")
        
        notebook = tkinter.ttk.Notebook(final_window)
        notebook.pack(fill="both", expand=True)

        # 탭1 : 분석 결과를 이미지로 표시
        frame_analysis_display = tk.Frame(final_window)
        notebook.add(frame_analysis_display, text = '분석 표시')

        # 탭2: 분석 결과 탭 (예: 최종 점수 및 음성 분석 결과 등)
        frame_final_result = tk.Frame(notebook)
        notebook.add(frame_final_result, text='분석 결과')

        # ---------------------------------------------------------
        # 이 프레임은 분석 결과를 표시해주는 프레임(분석 표시 탭)
        # 좌측 프레임
        left_frame = tk.Frame(frame_analysis_display, width=500, height=600)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 우측 프레임
        right_frame = tk.Frame(frame_analysis_display, width=500, height=600)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # 좌측 프레임에 얼굴 이미지를 표시시
        face_img_label = tk.Label(left_frame)
        face_img_label.pack(fill="both", expand=True, pady=10)
        au_text_label = tk.Label(right_frame, text="", font=("Arial", 12))
        au_text_label.pack(side="top", fill="both", expand=True, pady=10)
        self.current_face_index=0
        
        image_files = sorted([f for f in os.listdir(self.captured_folder) if f.endswith(".jpg")])
        for i in range(len(image_files)):
            intensity_score = 0
            for j in range(6):
                intensity_score += face_intensity[i][j]
            face_scores.append(intensity_score)

        # AU25, AU5, AU1 or AU4, AU12 or AU15 => 최대 20점
        face_count = len(face_scores)
        total_score = 0
        try:           
            for score in face_scores:
                if score < 1:
                    face_count -= 1
                else:
                    total_score += score
            average_score = total_score / face_count
        except ZeroDivisionError:
            average_score = 0

        if 0 <= average_score < 2:
            face_result = 1
        elif average_score < 4:
            face_result = 2
        elif average_score < 7:
            face_result = 3
        elif average_score < 11:
            face_result = 4
        else:
            face_result = 5

        def update_face_display():
            if 0 <= self.current_face_index < len(image_files):         
                if face_preds[self.current_face_index] is not None:
                    # AU 결과를 문자열로 생성 (예: 0: Inactive, 1: Active)
                    au_labels = ['AU1', 'AU4', 'AU5', 'AU12', 'AU15', 'AU25']
                    results = {label: ("Active" if pred == 1 else "Inactive") 
                            for label, pred in zip(au_labels, face_preds[self.current_face_index].flatten())}
                    result_text = "\n".join([f"{label}: {status}" for label, status in results.items()])
                    result_text = result_text + "\n" + str(face_scores[self.current_face_index]) + "점"
                else:
                    result_text = "얼굴 분석 실패"
                # 얼굴 이미지를 PIL.ImageTk.PhotoImage로 변환
                face_rgb = cv2.cvtColor(face_crops[self.current_face_index], cv2.COLOR_BGR2RGB)
                img = Image.fromarray(face_rgb)
                img = img.resize((500, 500), Image.LANCZOS)
                imgtk = ImageTk.PhotoImage(image=img)
                face_img_label.config(image=imgtk)
                face_img_label.image = imgtk  # 참조 유지
                au_text_label.config(text=result_text)
            else:
                messagebox.showinfo("알림", "더 이상 캡쳐된 얼굴이 없습니다.")

        def final_face_analysis():
            au_total_labels = ['AU1_Active', 'AU4_Active', 'AU5_Active', 'AU12_Active', 
                                'AU15_Active', 'AU25_Active']
            au_total_counts = [0] * 6
            for j in range(len(image_files)):
                preds = face_preds[j]
                if preds is not None:
                    for i in range(6):
                        au_total_counts[i] += int(preds.flatten()[i])

            # 예를 들어, 총 이미지 개수 대비 평균 활성 AU 개수도 계산 가능
            result_lines = []
            for label, count in zip(au_total_labels, au_total_counts):
                result_lines.append(f"{label}: {count}")
            result_text = "\n".join(result_lines)
            result_text = result_text + "\n" + "총 " + str(average_score) + " 점수로" + "\n" + "거짓말 확률" + str(face_result) + "단계입니다."
            au_text_label.config(text=result_text)

        # 사진 관련 버튼을 담을 프레임
        photo_button_frame = tk.Frame(right_frame)
        photo_button_frame.pack(fill="x", padx=10, pady=10)

        # "다음 사진" 버튼: 좌측 프레임에서 다음 캡쳐된 얼굴로 전환
        tk.Button(photo_button_frame, text="이전 사진", 
                command=lambda: (setattr(self, 'current_face_index', self.current_face_index - 1), update_face_display()),
                width=15, height=2).pack(side="left", fill="x", expand=True, padx= 10, pady=10)
        tk.Button(photo_button_frame, text="다음 사진", 
                command=lambda: (setattr(self, 'current_face_index', self.current_face_index + 1), update_face_display()),
                width=15, height=2).pack(side="right", fill="x", expand=True, padx= 10, pady=10)

        # 우측 프레임에 "다음 분석" 버튼: 목소리 분석 결과를 새 창으로 표시
        def run_voice_analysis_and_display():
            self.voice_analyzer.multi_analysis(mean_pitch, mean_intensity, jitter, shimmer, 
                                pitchs, pitchs_cleaned, intensity_values, 
                                recognized_text, temp_array, pause_percentage, cumulative_pause, voice_info, parent=frame_analysis_display)
            # 새 창에 목소리 분석 결과 표시 (여기서는 간단하게 Label로 표시)

        # 분석 관련 버튼을 담을 프레임
        analysis_button_frame = tk.Frame(right_frame)
        analysis_button_frame.pack(fill="x", padx=10, pady=10)

        tk.Button(analysis_button_frame, text="최종 얼굴 분석", 
                command=final_face_analysis, 
                width=15, height=2).pack(side="left",fill="x", expand=True, pady=10)
        tk.Button(analysis_button_frame, text="최종 목소리 분석", 
                command=run_voice_analysis_and_display, 
                width=15, height=2).pack(side="right",fill="x", expand=True, pady=10)
        # ---------------------------------------------------------------
        # 탭 2 관련 프레임
        # 먼저 최종 점수 산출 방식을 위한 라디오 버튼 변수 생성
        scoring_method = tk.StringVar(value="max")  # 기본값은 "max"

        def run_final_score_output():
            score = {"목소리 분석": 0,
                     "얼굴 분석": 0,
                     "폴리그래프 분석": 0}
            output_lines = []
            selected_scores = []
            final_score = None

            if check1.get() == 1:
                score['목소리 분석'] = result_score
            if check2.get() == 1:
                score['얼굴 분석'] = face_result

            for key, value in score.items():
                if value != 0:
                    selected_scores.append(value)
                    output_lines.append(f"{key}의 점수는 {value}점,")
            # 체크된 항목이 있을 경우 최종 점수를 덧붙입니다.
            if selected_scores:
                if scoring_method.get() == "max":
                    final_score = max(selected_scores)
                    output_lines.append(f"최종 분석 결과, 거짓말 {final_score}단계입니다.")
                elif scoring_method.get() == "average":
                    final_score = ceil(sum(selected_scores) / len(selected_scores))
                    output_lines.append(f"최종 분석 결과, 거짓말 {final_score}단계입니다.")
                final_text = "\n".join(output_lines)
            else:
                final_text = "추가할 요소를 선택해주세요."

            score_label.config(text=final_text)

            # 그래프 업데이트: final_score가 계산되었을 때만
            graph_canvas.delete("all")  # 이전 그래프 삭제
            num_levels = 5
            canvas_width = 500
            canvas_height = 60
            margin_left = 5
            margin_right = 5
            margin_top = 5
            margin_bottom = 20  # 숫자를 위한 공간 확보

            usable_width = canvas_width - margin_left - margin_right
            bar_width = usable_width / num_levels
            for i in range(num_levels):
                # 각 단계별 막대를 그립니다.
                x1 = margin_left + i * bar_width
                y1 = margin_top
                x2 = margin_left + (i + 1) * bar_width - 2  # 막대 간 약간의 간격
                y2 = canvas_height - margin_bottom

                # 최종 점수에 해당하는 막대면 강조, 아니면 회색
                fill_color = "red" if final_score is not None and (i + 1) == final_score else "lightgray"

                graph_canvas.create_rectangle(x1, y1, x2, y2, fill=fill_color, outline="black")
                # 각 막대 중앙 아래에 숫자 표시
                graph_canvas.create_text((x1 + x2) / 2, y2 + 10, text=str(i+1), font=("Arial", 10))

        result_display_label = tk.Label(frame_final_result, text="최종 분석 결과가 여기에 표시됩니다.\n" + 
                                        "점수에 추가할 요소는 체크해주세요.", font=("Arial", 14))
        result_display_label.pack(pady=20)

        # checkbox와 radiobox 버튼을 두는 프레임
        final_checkbox_button_frame = tk.Frame(frame_final_result, bd=2, relief='solid')
        final_checkbox_button_frame.pack(fill = 'x', padx = 10, pady = 10)

        # 최종 결과를 표시할 프레임 내에 점수-그래프 영역
        score_graph_frame = tk.Frame(frame_final_result)
        score_graph_frame.pack(fill="both", expand=True, padx=10, pady=10)

        # 위에는 "거짓말 단계" 라벨
        score_label = tk.Label(score_graph_frame, text="거짓말 단계", font=("Arial", 12))
        score_label.pack(side="top", expand=True, pady=10)

        # 아래에는 그래프를 그릴 Canvas
        graph_canvas = tk.Canvas(score_graph_frame, width=500, height=70, bg="white")
        graph_canvas.pack(expand=True, pady=10)

        check1=tk.IntVar()
        check2=tk.IntVar()
        check3=tk.IntVar()

        # 왼쪽 프레임: 체크박스 영역
        checkbox_frame = tk.Frame(final_checkbox_button_frame)
        checkbox_frame.pack(side="left", padx=10, pady=10)
        checkbutton1=tk.Checkbutton(checkbox_frame, text="목소리 분석 결과", variable=check1)
        checkbutton2=tk.Checkbutton(checkbox_frame, text="얼굴 분석 결과", variable=check2)
        checkbutton3=tk.Checkbutton(checkbox_frame, text="폴리그래프 분석 결과(아직 구현 X)", variable=check3)
        checkbutton1.pack(anchor="w")
        checkbutton2.pack(anchor="w")
        checkbutton3.pack(anchor="w")

        # 오른쪽 프레임: 라디오 버튼 영역
        radiobutton_frame = tk.Frame(final_checkbox_button_frame)
        radiobutton_frame.pack(side="left", padx=10, pady=10)
        tk.Label(radiobutton_frame, text="점수 산출 방식 선택", font=("Arial", 12)).pack(anchor="w")
        rb_max = tk.Radiobutton(radiobutton_frame, text="최대값", variable=scoring_method, value="max")
        rb_average = tk.Radiobutton(radiobutton_frame, text="평균값", variable=scoring_method, value="average")
        rb_max.pack(anchor="w")
        rb_average.pack(anchor="w")

        tk.Button(final_checkbox_button_frame, text="최종 결과 산출", 
                command=run_final_score_output, 
                width=15, height=2).pack(fill="both", expand=True, pady=10)
        
        
        # 처음 캡쳐된 얼굴과 AU 결과를 표시
        update_face_display()


    def open_combined_analysis_window(self, entry_filename, parent = None):
        combined_window = tk.Toplevel(parent)
        combined_window.title("통합 분석")
        combined_window.geometry("900x600")

        tk.Label(text="파일 이름:" + entry_filename, font=("Arial", 10)).pack(side=tk.TOP, padx=10, fill="x", expand=True)
        # 상단에 컨트롤 패널: 분석 시작, 캡쳐, 녹음, 녹음 종료, 최종 분석 버튼
        control_frame = tk.Frame(combined_window)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)

        self.video_information = tk.Label(combined_window, font=("Arial", 10))
        self.video_information.pack(fill=tk.X, pady=10)
        # 하단에 실시간 웹캠 피드를 보여줄 영역
        video_label = tk.Label(combined_window)
        video_label.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True)
        
        tk.Button(control_frame, text="분석 시작", command=lambda: self.start_webcam(video_label, entry_filename), width=12, height=2).pack(side=tk.LEFT, padx=5, fill="x", expand=True)
        tk.Button(control_frame, text="자동 캡처 시작", command=lambda: self.capture_every_frame(entry_filename), width=12, height=2).pack(side=tk.LEFT, padx=5, fill="x", expand=True)
        tk.Button(control_frame, text="자동 캡처 중지", command=self.stop_auto_capture, width=12, height=2).pack(side=tk.LEFT, padx=5, fill="x", expand=True)
        combined_window.bind("<Shift_R>", lambda event: self.capture_frame(entry_filename, manual="manual"))
        
        # 파일 이름 입력 위젯 (녹음 파일 저장을 위해)
        tk.Button(control_frame, text="녹음 시작", 
                  command=self.start_recording, width=12, height=2).pack(side=tk.LEFT, padx=5, fill="x", expand=True)
        tk.Button(control_frame, text="녹음 종료", 
                  command=lambda: self.stop_recording_and_save(entry_filename), width=12, height=2).pack(side=tk.LEFT, padx=5, fill="x", expand=True)
        tk.Button(control_frame, text="최종 분석", 
                  command=lambda: self.run_final_analysis(entry_filename, parent=combined_window), 
                  width=12, height=2).pack(side=tk.LEFT, padx=5, fill="x", expand=True)
        
        
        
if __name__ == "__main__":
    root = tk.Tk()
    root.title("통합 분석 프로그램")
    app = CombinedAnalyzer()
    # CombinedAnalyzer.open_combined_analysis_window()가 자체적으로 Toplevel 창을 생성하므로, 메인 창을 감추거나 그냥 실행합니다.
    app.open_combined_analysis_window()
    root.mainloop()
