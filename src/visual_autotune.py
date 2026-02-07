#!/usr/bin/env python3
import numpy as np
import sounddevice as sd
import threading
import time
from collections import deque
from visualizer import AudioVisualizer, SpectrumAnalyzer, WaveformDisplay, FrequencyMeter

class VisualAutoTune:
    def __init__(self, sample_rate=44100, block_size=1024):
        self.sample_rate = sample_rate
        self.block_size = block_size
        
        self.visualizer = AudioVisualizer(sample_rate, block_size)
        
        self.analysis_buffer = deque(maxlen=4096)
        
        self.params = {
            'bypass': False,
            'strength': 0.8,
            'retune_speed': 0.1,
            'key': 0,
            'scale': [0, 2, 4, 5, 7, 9, 11],
            'confidence_threshold': 0.15
        }
        
        self.current_f0 = 0.0
        self.current_confidence = 0.0
        self.target_ratio = 1.0
        self.smoothed_ratio = 1.0
        
        self.notes = [82.41, 87.31, 92.50, 98.00, 103.83, 110.00, 116.54, 123.47,
                     130.81, 138.59, 146.83, 155.56, 164.81, 174.61, 185.00, 196.00,
                     207.65, 220.00, 233.08, 246.94, 261.63, 277.18, 293.66, 311.13,
                     329.63, 349.23, 369.99, 392.00, 415.30, 440.00, 466.16, 493.88]
        
        self.running = False
        self.stream = None
        
        self.visualization_threads = []
        
    def pitch_detect(self, signal):
        if len(signal) < 1024:
            return 0.0, 0.0
            
        windowed = signal * np.hanning(len(signal))
        
        autocorr = np.correlate(windowed, windowed, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        
        min_period = int(self.sample_rate / 600)
        max_period = int(self.sample_rate / 80)
        
        if max_period < len(autocorr):
            valid_autocorr = autocorr[min_period:max_period]
            if len(valid_autocorr) > 0:
                peak_idx = np.argmax(valid_autocorr) + min_period
                confidence = valid_autocorr[peak_idx - min_period] / np.max(valid_autocorr)
                
                if peak_idx > 0:
                    freq = self.sample_rate / peak_idx
                    return freq, confidence
        
        return 0.0, 0.0
    
    def find_nearest_note(self, freq):
        if freq <= 0:
            return freq
            
        distances = [abs(freq - note) for note in self.notes]
        nearest_idx = np.argmin(distances)
        return self.notes[nearest_idx]
    
    def pitch_shift(self, signal, ratio):
        if abs(ratio - 1.0) < 0.01:
            return signal
            
        n = len(signal)
        new_length = int(n / ratio)
        
        indices = np.linspace(0, n-1, new_length)
        resampled = np.interp(indices, np.arange(n), signal)
        
        if len(resampled) < n:
            resampled = np.tile(resampled, (n // len(resampled)) + 1)[:n]
        else:
            resampled = resampled[:n]
            
        return resampled.astype(np.float32)
    
    def audio_callback(self, indata, outdata, frames, time, status):
        try:
            input_signal = indata[:, 0].astype(np.float32)
            
            self.analysis_buffer.extend(input_signal)
            
            self.visualizer.update_audio_data(input_signal)
            
            rms = np.sqrt(np.mean(input_signal**2))
            
            if rms > 0.02 and len(self.analysis_buffer) >= 2048:
                analysis_frame = np.array(list(self.analysis_buffer)[-2048:])
                detected_freq, confidence = self.pitch_detect(analysis_frame)
                
                self.current_f0 = detected_freq
                self.current_confidence = confidence
                
                if confidence > self.params['confidence_threshold'] and 100 < detected_freq < 800:
                    target_freq = self.find_nearest_note(detected_freq)
                    self.target_ratio = target_freq / detected_freq
                else:
                    self.target_ratio = 1.0
            else:
                self.target_ratio = 1.0
            
            alpha = self.params['retune_speed']
            self.smoothed_ratio = alpha * self.target_ratio + (1 - alpha) * self.smoothed_ratio
            
            if not self.params['bypass'] and abs(self.smoothed_ratio - 1.0) > 0.02:
                shifted = self.pitch_shift(input_signal, self.smoothed_ratio)
                strength = self.params['strength']
                output_signal = strength * shifted + (1 - strength) * input_signal
            else:
                output_signal = input_signal
            
            output_signal = np.clip(output_signal, -0.9, 0.9)
            
            outdata[:, 0] = output_signal
            if outdata.shape[1] > 1:
                outdata[:, 1] = output_signal
                
        except Exception as e:
            outdata[:, 0] = indata[:, 0]
            if outdata.shape[1] > 1:
                outdata[:, 1] = indata[:, 0]
    
    def start_audio(self):
        try:
            self.running = True
            self.stream = sd.Stream(
                callback=self.audio_callback,
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=1,
                dtype=np.float32,
                latency='low'
            )
            self.stream.start()
            print("Visual Auto-Tune started")
            
        except Exception as e:
            print(f"Could not start audio: {e}")
    
    def stop_audio(self):
        self.running = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
        print("Visual Auto-Tune stopped")
    
    def launch_spectrum_analyzer(self):
        def run_spectrum():
            spectrum = SpectrumAnalyzer(self.visualizer)
            spectrum.run()
        
        thread = threading.Thread(target=run_spectrum, daemon=True)
        thread.start()
        self.visualization_threads.append(thread)
    
    def launch_waveform_display(self):
        def run_waveform():
            waveform = WaveformDisplay(self.visualizer)
            waveform.run()
        
        thread = threading.Thread(target=run_waveform, daemon=True)
        thread.start()
        self.visualization_threads.append(thread)
    
    def launch_frequency_meter(self):
        def run_frequency():
            freq_meter = FrequencyMeter(self.visualizer)
            freq_meter.run()
        
        thread = threading.Thread(target=run_frequency, daemon=True)
        thread.start()
        self.visualization_threads.append(thread)
    
    def set_strength(self, strength):
        self.params['strength'] = max(0.0, min(1.0, strength))
    
    def set_retune_speed(self, speed):
        self.params['retune_speed'] = max(0.001, min(0.5, speed))
    
    def toggle_bypass(self):
        self.params['bypass'] = not self.params['bypass']
        return self.params['bypass']
    
    def get_status(self):
        return {
            'frequency': self.current_f0,
            'confidence': self.current_confidence,
            'ratio': self.smoothed_ratio,
            'bypass': self.params['bypass'],
            'strength': self.params['strength'],
            'retune_speed': self.params['retune_speed']
        }

def main():
    autotune = VisualAutoTune()
    
    print("Visual Auto-Tune with Real-time Analysis")
    print("Commands:")
    print("s: Start/Stop audio")
    print("1: Launch Spectrum Analyzer")
    print("2: Launch Waveform Display") 
    print("3: Launch Frequency Meter")
    print("4: Launch All Visualizations")
    print("b: Toggle Bypass")
    print("+/-: Adjust Strength")
    print(">/< : Adjust Retune Speed")
    print("q: Quit")
    
    audio_started = False
    
    try:
        while True:
            cmd = input("Enter command: ").strip().lower()
            
            if cmd == 'q':
                break
            elif cmd == 's':
                if not audio_started:
                    autotune.start_audio()
                    audio_started = True
                else:
                    autotune.stop_audio()
                    audio_started = False
            elif cmd == '1':
                autotune.launch_spectrum_analyzer()
                print("Spectrum Analyzer launched")
            elif cmd == '2':
                autotune.launch_waveform_display()
                print("Waveform Display launched")
            elif cmd == '3':
                autotune.launch_frequency_meter()
                print("Frequency Meter launched")
            elif cmd == '4':
                autotune.launch_spectrum_analyzer()
                time.sleep(0.5)
                autotune.launch_waveform_display()
                time.sleep(0.5)
                autotune.launch_frequency_meter()
                print("All visualizations launched")
            elif cmd == 'b':
                bypass = autotune.toggle_bypass()
                print(f"Bypass: {'ON' if bypass else 'OFF'}")
            elif cmd == '+':
                current = autotune.params['strength']
                autotune.set_strength(current + 0.1)
                print(f"Strength: {autotune.params['strength']:.1f}")
            elif cmd == '-':
                current = autotune.params['strength']
                autotune.set_strength(current - 0.1)
                print(f"Strength: {autotune.params['strength']:.1f}")
            elif cmd == '>':
                current = autotune.params['retune_speed']
                autotune.set_retune_speed(current + 0.02)
                print(f"Retune Speed: {autotune.params['retune_speed']:.3f}")
            elif cmd == '<':
                current = autotune.params['retune_speed']
                autotune.set_retune_speed(current - 0.02)
                print(f"Retune Speed: {autotune.params['retune_speed']:.3f}")
            elif cmd == 'status':
                status = autotune.get_status()
                print(f"Frequency: {status['frequency']:.1f}Hz")
                print(f"Confidence: {status['confidence']:.2f}")
                print(f"Ratio: {status['ratio']:.3f}")
                print(f"Bypass: {status['bypass']}")
                print(f"Strength: {status['strength']:.1f}")
                print(f"Retune Speed: {status['retune_speed']:.3f}")
            
    except KeyboardInterrupt:
        print("Shutting down...")
    finally:
        autotune.stop_audio()

if __name__ == "__main__":
    main()