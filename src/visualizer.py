#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from collections import deque
import threading
import time

class AudioVisualizer:
    def __init__(self, sample_rate=44100, buffer_size=2048):
        self.sample_rate = sample_rate
        self.buffer_size = buffer_size
        
        self.audio_buffer = deque(maxlen=buffer_size * 4)
        self.spectrum_data = np.zeros(buffer_size // 2)
        self.waveform_data = np.zeros(buffer_size)
        
        self.freq_bins = np.fft.fftfreq(buffer_size, 1/sample_rate)[:buffer_size//2]
        self.time_axis = np.arange(buffer_size) / sample_rate
        
        self.running = False
        self.update_lock = threading.Lock()
        
    def update_audio_data(self, audio_data):
        with self.update_lock:
            self.audio_buffer.extend(audio_data)
            
            if len(self.audio_buffer) >= self.buffer_size:
                current_buffer = np.array(list(self.audio_buffer)[-self.buffer_size:])
                
                self.waveform_data = current_buffer
                
                windowed = current_buffer * np.hanning(len(current_buffer))
                fft = np.fft.fft(windowed)
                magnitude = np.abs(fft[:len(fft)//2])
                self.spectrum_data = 20 * np.log10(magnitude + 1e-10)

class SpectrumAnalyzer:
    def __init__(self, visualizer):
        self.visualizer = visualizer
        self.root = tk.Tk()
        self.root.title("Auto-Tune Spectrum Analyzer")
        self.root.geometry("800x600")
        
        self.setup_plots()
        self.animation = animation.FuncAnimation(
            self.fig, self.update_plots, interval=50, blit=False
        )
        
    def setup_plots(self):
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        self.ax1.set_title("Real-time Waveform")
        self.ax1.set_xlabel("Time (s)")
        self.ax1.set_ylabel("Amplitude")
        self.ax1.set_ylim([-1, 1])
        self.ax1.grid(True, alpha=0.3)
        self.line1, = self.ax1.plot([], [], 'b-', linewidth=1)
        
        self.ax2.set_title("Spectrum Analyzer")
        self.ax2.set_xlabel("Frequency (Hz)")
        self.ax2.set_ylabel("Magnitude (dB)")
        self.ax2.set_xlim([0, 2000])
        self.ax2.set_ylim([-80, 20])
        self.ax2.grid(True, alpha=0.3)
        self.line2, = self.ax2.plot([], [], 'r-', linewidth=1)
        
        self.canvas = FigureCanvasTkAgg(self.fig, self.root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        control_frame = tk.Frame(self.root)
        control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Button(control_frame, text="Close", command=self.close, bg='red', fg='white').pack(side=tk.RIGHT)
        
    def update_plots(self, frame):
        with self.visualizer.update_lock:
            time_data = self.visualizer.time_axis
            waveform = self.visualizer.waveform_data
            
            self.line1.set_data(time_data, waveform)
            
            freq_data = self.visualizer.freq_bins
            spectrum = self.visualizer.spectrum_data
            
            valid_indices = (freq_data >= 0) & (freq_data <= 2000)
            self.line2.set_data(freq_data[valid_indices], spectrum[valid_indices])
            
        return self.line1, self.line2
        
    def close(self):
        self.root.quit()
        self.root.destroy()
        
    def run(self):
        self.root.mainloop()

class WaveformDisplay:
    def __init__(self, visualizer):
        self.visualizer = visualizer
        self.root = tk.Tk()
        self.root.title("Auto-Tune Waveform Display")
        self.root.geometry("800x400")
        
        self.setup_waveform_plot()
        self.animation = animation.FuncAnimation(
            self.fig, self.update_waveform, interval=30, blit=False
        )
        
    def setup_waveform_plot(self):
        self.fig, self.ax = plt.subplots(1, 1, figsize=(12, 5))
        
        self.ax.set_title("Real-time Audio Waveform")
        self.ax.set_xlabel("Sample")
        self.ax.set_ylabel("Amplitude")
        self.ax.set_ylim([-1.1, 1.1])
        self.ax.grid(True, alpha=0.3)
        
        self.line, = self.ax.plot([], [], 'g-', linewidth=0.8)
        
        self.canvas = FigureCanvasTkAgg(self.fig, self.root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        control_frame = tk.Frame(self.root)
        control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Button(control_frame, text="Close", command=self.close, bg='red', fg='white').pack(side=tk.RIGHT)
        
    def update_waveform(self, frame):
        with self.visualizer.update_lock:
            samples = np.arange(len(self.visualizer.waveform_data))
            waveform = self.visualizer.waveform_data
            
            self.line.set_data(samples, waveform)
            self.ax.set_xlim([0, len(waveform)])
            
        return self.line,
        
    def close(self):
        self.root.quit()
        self.root.destroy()
        
    def run(self):
        self.root.mainloop()

class FrequencyMeter:
    def __init__(self, visualizer):
        self.visualizer = visualizer
        self.root = tk.Tk()
        self.root.title("Pitch Detection Monitor")
        self.root.geometry("400x300")
        
        self.current_freq = tk.StringVar(value="0.0 Hz")
        self.target_freq = tk.StringVar(value="0.0 Hz")
        self.note_name = tk.StringVar(value="--")
        
        self.setup_display()
        self.update_display()
        
    def setup_display(self):
        main_frame = tk.Frame(self.root, bg='black')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        title_label = tk.Label(main_frame, text="PITCH MONITOR", 
                              font=('Arial', 16, 'bold'), bg='black', fg='cyan')
        title_label.pack(pady=10)
        
        freq_frame = tk.Frame(main_frame, bg='black')
        freq_frame.pack(pady=20)
        
        tk.Label(freq_frame, text="Current Frequency:", 
                font=('Arial', 12), bg='black', fg='white').pack()
        
        freq_label = tk.Label(freq_frame, textvariable=self.current_freq,
                             font=('Arial', 20, 'bold'), bg='black', fg='lime')
        freq_label.pack(pady=5)
        
        note_frame = tk.Frame(main_frame, bg='black')
        note_frame.pack(pady=10)
        
        tk.Label(note_frame, text="Note:", 
                font=('Arial', 12), bg='black', fg='white').pack()
        
        note_label = tk.Label(note_frame, textvariable=self.note_name,
                             font=('Arial', 18, 'bold'), bg='black', fg='yellow')
        note_label.pack(pady=5)
        
        tk.Button(main_frame, text="Close", command=self.close, 
                 bg='red', fg='white', font=('Arial', 10, 'bold')).pack(pady=20)
        
    def freq_to_note(self, freq):
        if freq <= 0:
            return "--"
        
        A4 = 440.0
        note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        
        midi_num = 69 + 12 * np.log2(freq / A4)
        note_index = int(round(midi_num)) % 12
        octave = int(round(midi_num)) // 12 - 1
        
        return f"{note_names[note_index]}{octave}"
    
    def estimate_frequency(self, audio_data):
        if len(audio_data) < 1024:
            return 0.0
            
        windowed = audio_data * np.hanning(len(audio_data))
        autocorr = np.correlate(windowed, windowed, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        
        min_period = int(self.visualizer.sample_rate / 800)
        max_period = int(self.visualizer.sample_rate / 80)
        
        if max_period < len(autocorr):
            valid_autocorr = autocorr[min_period:max_period]
            if len(valid_autocorr) > 0:
                peak_idx = np.argmax(valid_autocorr) + min_period
                if peak_idx > 0:
                    return self.visualizer.sample_rate / peak_idx
        
        return 0.0
        
    def update_display(self):
        with self.visualizer.update_lock:
            freq = self.estimate_frequency(self.visualizer.waveform_data)
            
            self.current_freq.set(f"{freq:.1f} Hz")
            self.note_name.set(self.freq_to_note(freq))
            
        self.root.after(100, self.update_display)
        
    def close(self):
        self.root.quit()
        self.root.destroy()
        
    def run(self):
        self.root.mainloop()

def launch_spectrum_analyzer(visualizer):
    spectrum = SpectrumAnalyzer(visualizer)
    spectrum.run()

def launch_waveform_display(visualizer):
    waveform = WaveformDisplay(visualizer)
    waveform.run()

def launch_frequency_meter(visualizer):
    freq_meter = FrequencyMeter(visualizer)
    freq_meter.run()

if __name__ == "__main__":
    visualizer = AudioVisualizer()
    
    dummy_data = np.random.normal(0, 0.1, 2048)
    for _ in range(10):
        visualizer.update_audio_data(dummy_data)
        time.sleep(0.1)
    
    spectrum = SpectrumAnalyzer(visualizer)
    spectrum.run()