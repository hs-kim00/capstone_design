# main.py
import tkinter as tk
from tkinter import messagebox
from tkinter.simpledialog import askstring
import sys
from my_package import FaceAnalyzer, VoiceAnalyzer, CombinedAnalyzer

class LieDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("거짓말 탐지 프로그램")
        self.root.geometry("400x300")

        self.face_analyzer = FaceAnalyzer(device="cpu", target_size=224)
        self.voice_analyzer = VoiceAnalyzer()
        self.combined_analyzer = CombinedAnalyzer()

        self.create_main_interface()

        # 메인 창 종료시 모든 창 및 스레드를 종료하는 콜백 설정
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def on_close(self):
        try:
            if hasattr(self.combined_analyzer, "auto_capture_thread") and self.combined_analyzer.auto_capture_thread is not None:
                self.combined_analyzer.stop_auto_capture()
        except Exception as e:
            print("스레드 종료 중 오류:", e)
        
        # 열려 있는 모든 Toplevel 창 종료
        for widget in self.root.winfo_children():
            try:
                widget.destroy()
            except Exception as e:
                print("위젯 종료 오류:", e)
        
        # Tkinter 루프 종료
        print("프로그램을 종료합니다")
        self.root.quit()
        self.root.destroy()

    def create_main_interface(self):
        tk.Label(self.root, text="거짓말 탐지 프로그램", font=("Arial", 14)).pack(pady=20)
        
        tk.Button(self.root, text="얼굴 분석", command=self.run_face_analysis, width=20, height=2).pack(pady=5)
        tk.Button(self.root, text="목소리 분석", command=self.open_voice_analysis_window, width=20, height=2).pack(pady=5)
        tk.Button(self.root, text="통합 분석", command=self.run_combined_analysis, width=20, height=2).pack(pady=5)
        tk.Button(self.root, text="종료", command=self.on_close, width=20, height=2).pack(pady=20)

    def run_face_analysis(self):
        messagebox.showinfo("얼굴 분석", "얼굴 분석을 시작합니다.")
        self.face_analyzer.mainFaceAnalysis(self.root)

    def open_voice_analysis_window(self):
        voice_window = tk.Toplevel(self.root)
        voice_window.title("목소리 분석")
        voice_window.geometry("300x500")
        
        tk.Label(voice_window, text="목소리 분석", font=("Arial", 12)).pack(pady=10)
        
        # 파일 이름 입력을 위한 텍스트 위젯 (분석할 파일 이름, 확장자 제외)
        tk.Label(voice_window, text="파일 이름 (확장자 제외):", font=("Arial", 10)).pack(pady=5)
        entry_filename = tk.Entry(voice_window, width=20)
        entry_filename.pack(pady=5)
        
        tk.Button(voice_window, text="녹음 시작", command= lambda: self.voice_analyzer.mainRecord("녹음 시작", entry_filename.get()), 
                  width=15, height=2).pack(pady=5)
        tk.Button(voice_window, text="녹음 종료", command= lambda: self.voice_analyzer.mainRecord("녹음 종료", entry_filename.get()), 
                  width=15, height=2).pack(pady=5)
      
        # 분석 버튼: 텍스트 박스의 내용을 읽어 파일 이름으로 전달
        tk.Button(
            voice_window, 
            text="분석", 
            command=lambda: self.voice_analyzer.mainRecord("분석", entry_filename.get(), True), 
            width=15, height=2
        ).pack(pady=5)
        
        tk.Button(voice_window, text="뒤로가기", command=voice_window.destroy, width=15, height=2).pack(pady=5)
    
    def run_combined_analysis(self): 
        filename = askstring("통합 분석", "통합 분석을 시작합니다.")
        self.combined_analyzer.open_combined_analysis_window(filename, parent=self.root)

if __name__ == "__main__":
    root = tk.Tk()
    app = LieDetectionApp(root)
    root.mainloop()
    sys.exit(0)
