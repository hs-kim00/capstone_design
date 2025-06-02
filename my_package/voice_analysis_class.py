# voice_analysis_class.py
import wave
import os
import parselmouth
from parselmouth.praat import call
import matplotlib.pyplot as plt
import tkinter as tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import speech_recognition as sr
import pyaudio
from tkinter import messagebox
import threading
import subprocess
from .config import AUDIO_SAVE_PATH, FFMPEG_PATH

class VoiceAnalyzer:
    def __init__(self):
        self.FFMPEG_PATH = FFMPEG_PATH
        self.DEFAULT_SAVE_PATH = AUDIO_SAVE_PATH

        if not os.path.exists(self.DEFAULT_SAVE_PATH):
            os.makedirs(self.DEFAULT_SAVE_PATH)

        # 녹음 설정
        self.SAMPLE_RATE = 16000  # 샘플링 레이트 (Hz)
        self.CHANNELS = 1        # 채널 (1은 모노, 2는 스테레오)
        self.recordings = []      # 녹음 데이터를 저장할 리스트
        self.DEVICE_ID = 1
        self.CHUNK = 2048
        self.FORMAT = pyaudio.paInt16

    def convert_to_wav(self, input_file, output_file):
        """ffmpeg를 사용하여 음성을 flac 파일로 변환"""
        command = [
            self.FFMPEG_PATH, "-i", input_file, 
            "-c:a", "flac", "-y", output_file
        ]
        try:
            subprocess.run(command, check=True)
            print(f"변환 완료: {output_file}")
            return output_file
        except subprocess.CalledProcessError as e:
            print("ffmpeg 변환 오류:", e)
            return None

    def record_audio(self):
        self.recordings = []
        p = pyaudio.PyAudio()
        stream = p.open(format=self.FORMAT,
                        channels=self.CHANNELS,
                        rate=self.SAMPLE_RATE,
                        input=True,
                        input_device_index=self.DEVICE_ID,
                        frames_per_buffer=self.CHUNK)
        try:
            while self.recording:
                data = stream.read(self.CHUNK, exception_on_overflow=False)
                self.recordings.append(data)
        except Exception as e:
            print("녹음 중 오류 발생:", e)
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()
            print("녹음이 종료되었습니다.")

    def save_audio(self, filename="recording"):
        messagebox.showinfo("녹음 저장", f"녹음 파일을 {filename}" + '.wav' + "으로 저장합니다.")
        # 리스트에 저장된 데이터를 파일로 저장
        filename = os.path.join(self.DEFAULT_SAVE_PATH, filename + '.wav')
        with wave.open(filename, 'wb') as wf:
            wf.setnchannels(self.CHANNELS)
            wf.setsampwidth(2)  # 16비트 (2바이트)
            wf.setframerate(self.SAMPLE_RATE)
            wf.writeframes(b''.join(self.recordings))  # 녹음 데이터를 바이너리로 저장

    def analyze_audio(self, filename):
        print(f"{filename} 분석을 시작합니다...")
        snd = parselmouth.Sound(filename)

        # 스펙트로그램 정보 저장
        spectrogram = snd.to_spectrogram()
        Sxx = spectrogram.values
        times = np.linspace(0, spectrogram.xmax, Sxx.shape[1])
        frequencies = np.linspace(0, spectrogram.ymax, Sxx.shape[0])
        temp_array = [Sxx, times, frequencies]

        # 피치 분석
        pitch = snd.to_pitch(pitch_ceiling=300, pitch_floor=75)
        pitchs = pitch.selected_array['frequency']
        pitchs_cleaned = np.copy(pitchs)
        pitchs_cleaned[pitchs_cleaned == 0] = np.nan
        mean_pitch = np.nanmean(pitchs_cleaned)
        pitch_time_step = pitch.get_time_step()

        # 강도 분석
        intensity_threshold = 60.0
        intensity_cleaned = []
        intensity = call(snd, "To Intensity", 75, 0.0, "yes")
        intensity_values = intensity.values[0]
        base_mean = np.mean(intensity_values)

        # 평균보다 10 이상 큰 값만 저장
        intensity_cleaned = [v for v in intensity_values if v >= (base_mean + 10)]

        # 평균 계산
        cleaned_mean = np.nanmean(intensity_cleaned) if intensity_cleaned else np.nan
        mean_intensity = base_mean if np.isnan(cleaned_mean) else max(cleaned_mean, base_mean)
        intensity_time_step = intensity.get_time_step()

        # 발화 침묵 시간 계산
        pause_mask = intensity_values < intensity_threshold
        pause_percentage = (np.sum(pause_mask) / len(intensity_values)) * 100
        cumulative_pause = np.cumsum(pause_mask)

        ### ✅ 유의미한 발화 구간 추출(shimmer를 구하기 위한 intensity를 기준으로 추출)
        min_voiced_duration = 0.3  # 초 단위
        shimmer_segments = []
        current_segment = []

        for i, value in enumerate(intensity_values):
            if value >= intensity_threshold:
                current_segment.append(i)
            else:
                if current_segment:
                    if len(current_segment) > 1:
                        start_idx = current_segment[0]
                        end_idx = current_segment[-1]
                        duration = (end_idx - start_idx + 1) * intensity_time_step
                        if duration >= min_voiced_duration:
                            shimmer_segments.append((start_idx * intensity_time_step, (end_idx + 1) * intensity_time_step))
                    current_segment = []

        # 마지막 segment 처리
        if current_segment:
            start_idx = current_segment[0]
            end_idx = current_segment[-1]
            duration = (end_idx - start_idx + 1) * intensity_time_step
            if duration >= min_voiced_duration:
                shimmer_segments.append((start_idx * intensity_time_step, (end_idx + 1) * intensity_time_step))

        ### 유의미한 pitch 구간 추출(jitter의 정확한 값을 추출하기 위함)
        jitter_segments = []
        current_segment = []

        for i, value in enumerate(pitchs):
            if value > 0:
                current_segment.append(i)
            else:
                if current_segment:
                    if len(current_segment) > 1:
                        start_idx = current_segment[0]
                        end_idx = current_segment[-1]
                        duration = (end_idx - start_idx + 1) * pitch_time_step
                        if duration >= min_voiced_duration:
                            jitter_segments.append((start_idx * pitch_time_step, (end_idx + 1) * pitch_time_step))
                    current_segment = []
        if current_segment:
            start_idx = current_segment[0]
            end_idx = current_segment[-1]
            duration = (end_idx - start_idx + 1) * pitch_time_step
            if duration >= min_voiced_duration:
                jitter_segments.append((start_idx * pitch_time_step, (end_idx + 1) * pitch_time_step))


        # ⚠️ shimmer용 구간 없으면 분석 불가
        if not shimmer_segments:
            print("⚠️ 유의미한 발화 구간이 감지되지 않았습니다. shimmer 분석 불가능")
            shimmer_local = None
        else:
            shimmer_sounds = [snd.extract_part(from_time=start, to_time=end, preserve_times=False) for start, end in shimmer_segments]
            combined_shimmer_sound = parselmouth.Sound.concatenate(shimmer_sounds)
            point_process_shimmer = call(combined_shimmer_sound, "To PointProcess (periodic, cc)", 75, 300)
            shimmer_local = call([combined_shimmer_sound, point_process_shimmer], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)

        # ⚠️ jitter용 구간 없으면 분석 불가
        if not jitter_segments:
            print("⚠️ 유의미한 발화 구간이 감지되지 않았습니다. jitter 분석 불가능")
            jitter_local = None
        else:
            jitter_sounds = [snd.extract_part(from_time=start, to_time=end, preserve_times=False) for start, end in jitter_segments]
            combined_jitter_sound = parselmouth.Sound.concatenate(jitter_sounds)
            point_process_jitter = call(combined_jitter_sound, "To PointProcess (periodic, cc)", 75, 300)
            jitter_local = call(point_process_jitter, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)

        return (
            mean_pitch,
            mean_intensity,
            jitter_local,
            shimmer_local,
            pitchs,
            pitchs_cleaned,
            intensity_values,
            temp_array,
            pause_percentage,
            cumulative_pause
        )


    def calScore(self, mean_pitch, mean_intensity, jitter, shimmer, pause_percentage):
        if mean_pitch >= 80 and mean_pitch <= 100:
            result_pitch =  1
        elif mean_pitch <= 110:
            result_pitch = 2
        elif mean_pitch <= 120:
            result_pitch = 3
        elif mean_pitch <= 130:
            result_pitch = 4
        else:
            result_pitch = 5

        if mean_intensity >= 60 and mean_intensity <= 70:
            result_intensity =  1
        elif mean_intensity <= 75:
            result_intensity = 2
        elif mean_intensity <= 80:
            result_intensity = 3
        elif mean_intensity <= 85:
            result_intensity = 4
        else:
            result_intensity = 5

        if jitter is None or np.isnan(jitter):
            result_jitter =  0  # 분석 실패 시 0점
        if jitter < 0.02:
            result_jitter = 1
        elif jitter < 0.03:
            result_jitter = 2
        elif jitter < 0.035:
            result_jitter = 3
        elif jitter < 0.045:
            result_jitter = 4
        else:
            result_jitter = 5

        if shimmer is None or np.isnan(shimmer):
            result_shimmer =  0
        if shimmer < 0.17:
            result_shimmer = 1
        elif shimmer < 0.22:
            result_shimmer = 2
        elif shimmer < 0.27:
            result_shimmer = 3
        elif shimmer < 0.35:
            result_shimmer = 4
        else:
            result_shimmer = 5

        if pause_percentage <= 30:
            result_pause = 1
        elif pause_percentage <= 40:
            result_pause = 2
        elif pause_percentage <= 55:
            result_pause = 3
        elif pause_percentage <= 70:
            result_pause = 4
        else:
            result_pause = 5
            
        weights = {
        "pitch": 0.2,
        "intensity": 0.3,
        "jitter": 0.3,
        "shimmer": 0.1,
        "pause": 0.1
        }

        # 종합 점수 계산
        total_score = (
            result_pitch * weights["pitch"] +
            result_intensity * weights["intensity"] +
            result_jitter * weights["jitter"] +
            result_shimmer * weights["shimmer"] +
            result_pause * weights["pause"]
        )

        if total_score <= 1.5:
            result_score = 1
        elif total_score <= 2.5:
            result_score = 2
        elif total_score <= 3.5:
            result_score = 3
        elif total_score <= 4.5:
            result_score = 4
        else:
            result_score = 5

        return (result_pitch, result_intensity, result_jitter, 
                result_shimmer, result_pause, result_score)


    def plot_results(self, mean_pitch, mean_intensity, 
                     jitter, shimmer, pitchs, pitchs_cleaned, intensity_values, 
                     recognized_text, temp_array, pause_percentage, cumulative_pause, parent = None):
        
        voice_screen = tk.Toplevel(parent)
        voice_screen.title('목소리 분석 그래프')
        voice_screen.geometry('1200x800+0+0')
        voice_screen.config(bg = 'white')

        def open_result_frame():
            result_frame = tk.Toplevel(voice_screen)
            result_frame.title('분석 결과 창')
            result_frame.geometry('1280x720+50+50')
            result_frame.config(bg = 'white')
            
            meanLabel = tk.Label(result_frame, text = f'평균 주파수 : {mean_pitch}\n\n' +
                            f'평균 강도 : {mean_intensity}\n\n' + 
                            f'jitter : {jitter}\n\n' +
                            f'shimmer : {shimmer}\n\n' + 
                            f'pause_percentage : {pause_percentage}', bg='white', padx = 20, pady = 20, 
                            font= ('Times', 15), relief='groove', bd=3)
            meanLabel.place(x= 180, y= 50)

            (result_pitch, result_intensity, result_jitter, 
             result_shimmer, result_pause, result_score) = self.calScore(
                mean_pitch, mean_intensity, jitter, shimmer, pause_percentage)
            
            resultLabel = tk.Label(result_frame, text= f'목소리 피치는 {result_pitch}점\n\n' + 
                                f'목소리 강도는 {result_intensity}점\n\n' + 
                                f'지터는 {result_jitter}\n\n' + 
                                f'쉬머는 {result_shimmer}\n\n' + 
                                f'발화 침묵은 {result_pause}\n\n' + 
                                f'총 점수는 {result_score}점입니다.',
                                bg='white', padx = 20, pady = 20,
                                font= ('Times', 15), relief='groove', bd=3)
            resultLabel.place(x = 800, y =50)

            speechTextLabel = tk.Label(result_frame, text= '진술한 내용\n\n' + f'{recognized_text}', 
                                    font=('Arial', 15), relief='groove', bd=3, bg='white', 
                                    padx = 20, pady= 20, wraplength= 450)
            speechTextLabel.place(relx=0.5, rely=0.65, anchor="center")


        buttonShowResult = tk.Button(voice_screen, text='결과 창 열기', command=open_result_frame, fg='white', bg = 'black')
        buttonShowResult.pack(side = 'top', pady=10)

        fig = plt.figure(figsize = (13, 11), dpi = 100)
        ax1 = fig.add_subplot(411)
        ax2 = fig.add_subplot(412)
        ax3 = fig.add_subplot(413)
        ax4 = fig.add_subplot(414)

        Sxx, times, frequencies = temp_array
        c = ax1.pcolormesh(times, frequencies, np.log(Sxx + 1e-10), shading='auto', cmap='inferno')
        ax1.set_ylabel('Frequency [Hz]')
        ax1.set_xlabel('Time [sec]')
        ax1.set_title('Spectrogram', fontsize=10)
        fig.colorbar(c, ax=ax1, label='Log Intensity')

        ax2.plot(pitchs, color = 'blue', label = 'Pitch (Hz)')
        ax2.plot(pitchs_cleaned, color = 'red', label = 'Pitch (Hz)')
        ax2.set_title("Pitch Analysis", fontsize=10)
        ax2.set_xlabel('Time (frames)')
        ax2.set_ylabel('Frequency (Hz)')
        ax2.legend()

        ax3.plot(intensity_values, color = 'orange', label = 'Intensity (dB)')
        ax3.set_title("Intensity Analysis", fontsize=10)
        ax3.set_xlabel('Time (frames)')
        ax3.set_ylabel('Amplitude (dB)')

        ax4.plot(cumulative_pause, color='darkred', label='Cumulative Pause Time')
        ax4.set_xlabel('Time (frames)')
        ax4.set_title("Cumulative Pause Time Over Speech", fontsize=10)

        fig.tight_layout(pad=2.5)

        canvas = FigureCanvasTkAgg(fig, voice_screen)
        canvas.get_tk_widget().pack()
        canvas.draw()

    def mainRecord(self, chooseOne, filename = "No_name", singleAnalysis = False):
        if chooseOne == '녹음 시작':
            try:
                if hasattr(self, "recording_thread") and self.recording_thread.is_alive():
                    messagebox.showinfo("에러", "이미 녹음 중입니다.")
                    return
                # 녹음을 시작하고 별도의 스레드에서 실행
                self.recording = True
                self.recording_thread = threading.Thread(target=self.record_audio, daemon=True)
                self.recording_thread.start()
            except KeyboardInterrupt:
                print("녹음 종료.")
        elif chooseOne == "녹음 종료":
            # 녹음 종료를 위한 버튼에서 호출: 녹음 플래그를 False로 하고, 스레드 종료 후 저장
            # 녹음 시작이 되지 않았다면 recording_thread가 없을 수 있으므로 확인
            if hasattr(self, "recording_thread") and self.recording_thread.is_alive():
                self.recording = False
                self.recording_thread.join(timeout=2)
                self.save_audio(filename)
            else:
                print("녹음이 시작되지 않았습니다.")
        elif chooseOne == '분석':
            if filename is None or filename.strip() == "":
                messagebox.showinfo("오류", "파일 이름을 제공해주세요.")
                return
            full_path = os.path.join(self.DEFAULT_SAVE_PATH, f"{filename}.wav")
            full_path_flac = os.path.join(self.DEFAULT_SAVE_PATH, f"{filename}.flac")
            print(full_path)

            if not os.path.exists(full_path):
                messagebox.showinfo("오류", "해당 파일이 존재하지 않습니다.")
                return
            
            # WAV -> FLAC 변환
            audio_path = self.convert_to_wav(full_path, full_path_flac)

            r = sr.Recognizer()
            with sr.AudioFile(audio_path) as source:  
                audio = r.record(source)
                try:
                    recognized_text = r.recognize_google(audio, language='ko-KR')
                except sr.UnknownValueError:
                    print("음성을 인식할 수 없습니다.")
                    recognized_text = None
                except sr.RequestError as e:
                    print(f"구글 음성 인식 서비스 요청에 실패했습니다: {e}")
                    recognized_text = None
            
            if os.path.exists(audio_path):
                os.remove(audio_path)

            (mean_pitch, mean_intensity, jitter, shimmer, pitchs, 
             pitchs_cleaned, intensity_values, temp_array, pause_percentage, cumulative_pause) = self.analyze_audio(full_path)
            
            if singleAnalysis:
                self.plot_results(mean_pitch, mean_intensity, jitter, shimmer, 
                                pitchs, pitchs_cleaned, intensity_values, 
                                recognized_text, temp_array, pause_percentage, cumulative_pause)
            else:
                return (mean_pitch, mean_intensity, jitter, shimmer, 
                                pitchs, pitchs_cleaned, intensity_values, 
                                recognized_text, temp_array, pause_percentage, cumulative_pause)
            
    def multi_analysis(self, mean_pitch, mean_intensity, jitter, shimmer, 
                                pitchs, pitchs_cleaned, intensity_values, 
                                recognized_text, temp_array, pause_percentage, cumulative_pause, parent = None):
        self.plot_results(mean_pitch, mean_intensity, jitter, shimmer, 
                                pitchs, pitchs_cleaned, intensity_values, 
                                recognized_text, temp_array, pause_percentage, cumulative_pause, parent = None)