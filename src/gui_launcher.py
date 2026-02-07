#!/usr/bin/env python3
import tkinter as tk
from tkinter import ttk
import threading
import subprocess
import sys
import os

class AutoTuneLauncher:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Auto-Tune Studio Launcher")
        self.root.geometry("500x400")
        self.root.configure(bg='#2b2b2b')
        
        self.setup_ui()
        
    def setup_ui(self):
        title_label = tk.Label(self.root, text="AUTO-TUNE STUDIO", 
                              font=('Arial', 20, 'bold'), 
                              bg='#2b2b2b', fg='#00ffff')
        title_label.pack(pady=20)
        
        subtitle_label = tk.Label(self.root, text="Real-time Pitch Correction & Audio Visualization", 
                                 font=('Arial', 10), 
                                 bg='#2b2b2b', fg='#ffffff')
        subtitle_label.pack(pady=(0, 30))
        
        main_frame = tk.Frame(self.root, bg='#2b2b2b')
        main_frame.pack(expand=True, fill='both', padx=20)
        
        autotune_frame = tk.LabelFrame(main_frame, text="Auto-Tune Engines", 
                                      font=('Arial', 12, 'bold'),
                                      bg='#2b2b2b', fg='#ffff00')
        autotune_frame.pack(fill='x', pady=10)
        
        self.create_button(autotune_frame, "Visual Auto-Tune", 
                          "Advanced auto-tune with real-time visualization", 
                          self.launch_visual_autotune, '#00ff00')
        
        self.create_button(autotune_frame, "Simple Auto-Tune", 
                          "Natural pitch correction for vocals", 
                          self.launch_simple_autotune, '#00aa00')
        
        self.create_button(autotune_frame, "Stable Auto-Tune", 
                          "Optimized version for stability", 
                          self.launch_stable_autotune, '#008800')
        
        viz_frame = tk.LabelFrame(main_frame, text="Audio Visualization Tools", 
                                 font=('Arial', 12, 'bold'),
                                 bg='#2b2b2b', fg='#ff8800')
        viz_frame.pack(fill='x', pady=10)
        
        self.create_button(viz_frame, "Spectrum Analyzer", 
                          "Real-time frequency spectrum display", 
                          self.launch_spectrum, '#ff0000')
        
        self.create_button(viz_frame, "Waveform Display", 
                          "Live audio waveform visualization", 
                          self.launch_waveform, '#ff4400')
        
        effects_frame = tk.LabelFrame(main_frame, text="Voice Effects", 
                                     font=('Arial', 12, 'bold'),
                                     bg='#2b2b2b', fg='#8800ff')
        effects_frame.pack(fill='x', pady=10)
        
        self.create_button(effects_frame, "Robotic Voice", 
                          "Transform voice into robotic sound", 
                          self.launch_robotic, '#aa00aa')
        
        self.create_button(effects_frame, "Distorted Voice", 
                          "Add distortion and overdrive effects", 
                          self.launch_distorted, '#880088')
        
        utils_frame = tk.LabelFrame(main_frame, text="Utilities", 
                                   font=('Arial', 12, 'bold'),
                                   bg='#2b2b2b', fg='#00aaaa')
        utils_frame.pack(fill='x', pady=10)
        
        self.create_button(utils_frame, "Audio Test", 
                          "Check audio devices and settings", 
                          self.launch_audio_test, '#0088aa')
        
        exit_button = tk.Button(main_frame, text="EXIT", 
                               command=self.root.quit,
                               font=('Arial', 12, 'bold'),
                               bg='#cc0000', fg='white',
                               relief='raised', bd=3)
        exit_button.pack(pady=20)
        
    def create_button(self, parent, title, description, command, color):
        button_frame = tk.Frame(parent, bg='#2b2b2b')
        button_frame.pack(fill='x', padx=10, pady=5)
        
        button = tk.Button(button_frame, text=title, 
                          command=command,
                          font=('Arial', 10, 'bold'),
                          bg=color, fg='white',
                          relief='raised', bd=2,
                          width=20)
        button.pack(side='left', padx=(0, 10))
        
        desc_label = tk.Label(button_frame, text=description,
                             font=('Arial', 9),
                             bg='#2b2b2b', fg='#cccccc')
        desc_label.pack(side='left', anchor='w')
    
    def run_script(self, script_path):
        def run():
            try:
                script_dir = os.path.dirname(os.path.abspath(__file__))
                full_path = os.path.join(script_dir, script_path)
                
                if os.path.exists(full_path):
                    subprocess.Popen([sys.executable, full_path])
                else:
                    print(f"Script not found: {full_path}")
            except Exception as e:
                print(f"Error launching {script_path}: {e}")
        
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
    
    def launch_visual_autotune(self):
        self.run_script('visual_autotune.py')
    
    def launch_simple_autotune(self):
        self.run_script('../examples/simple_autotune.py')
    
    def launch_stable_autotune(self):
        self.run_script('../examples/stable_autotune.py')
    
    def launch_spectrum(self):
        self.run_script('visualizer.py')
    
    def launch_waveform(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        code = """
from visualizer import AudioVisualizer, WaveformDisplay
import numpy as np
import time

visualizer = AudioVisualizer()
for _ in range(5):
    dummy_data = np.random.normal(0, 0.1, 1024)
    visualizer.update_audio_data(dummy_data)
    time.sleep(0.1)

waveform = WaveformDisplay(visualizer)
waveform.run()
"""
        try:
            subprocess.Popen([sys.executable, '-c', code], cwd=script_dir)
        except Exception as e:
            print(f"Error launching waveform: {e}")
    
    def launch_robotic(self):
        self.run_script('../effects/robotic_voice.py')
    
    def launch_distorted(self):
        self.run_script('../effects/distorted_voice.py')
    
    def launch_audio_test(self):
        self.run_script('../tests/check_audio.py')
    
    def run(self):
        self.root.mainloop()

def main():
    launcher = AutoTuneLauncher()
    launcher.run()

if __name__ == "__main__":
    main()