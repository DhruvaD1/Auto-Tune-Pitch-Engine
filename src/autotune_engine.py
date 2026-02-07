#!/usr/bin/env python3
import numpy as np
import sounddevice as sd
import threading
import time
from collections import deque
from scipy import signal
import queue

class AutoTuneEngine:
    def __init__(self, sample_rate=48000, block_size=1024):
        self.sample_rate = sample_rate
        self.block_size = block_size
        
        self.input_buffer = np.zeros(block_size, dtype=np.float32)
        self.output_buffer = np.zeros(block_size, dtype=np.float32)
        
        self.analysis_window_size = 4096
        self.analysis_buffer = deque(maxlen=self.analysis_window_size)
        
        self.params = {
            'bypass': False,
            'strength': 1.0,
            'retune_speed': 0.8,
            'key': 0,
            'scale': [0, 2, 4, 5, 7, 9, 11],
            'confidence_threshold': 0.1
        }
        
        self.current_f0 = 0.0
        self.current_confidence = 0.0
        self.target_ratio = 1.0
        self.smoothed_ratio = 1.0
        
        self.hp_filter = None
        self.init_filters()
        
        self.pitch_marks = []
        self.grain_buffer = []
        self.overlap_buffer = np.zeros(block_size * 2, dtype=np.float32)
        
        self.running = False
        self.stream = None
        
    def init_filters(self):
        sos = signal.butter(4, 80, btype='hp', fs=self.sample_rate, output='sos')
        self.hp_filter = signal.sosfilt_zi(sos)
        self.hp_sos = sos
        
    def preprocess(self, x):
        x_filt, self.hp_filter = signal.sosfilt(self.hp_sos, x, zi=self.hp_filter)
        
        rms = np.sqrt(np.mean(x_filt**2))
        if rms < 0.01:
            x_filt *= 0.1
            
        return x_filt
    
    def yin_pitch_detect(self, x):
        N = len(x)
        if N < 1024:
            return 0.0, 0.0
            
        windowed = x * np.hanning(N)
        
        tau_max = min(N // 2, self.sample_rate // 80)
        tau_min = self.sample_rate // 300
        
        d = np.zeros(tau_max)
        for tau in range(tau_min, tau_max):
            if tau >= N:
                break
            diff = windowed[:-tau] - windowed[tau:]
            d[tau] = np.sum(diff**2)
        
        d_prime = np.zeros_like(d)
        d_prime[0] = 1.0
        
        for tau in range(1, len(d)):
            if tau == 0:
                continue
            cumsum = np.sum(d[1:tau+1])
            if cumsum > 0:
                d_prime[tau] = d[tau] / (cumsum / tau)
            else:
                d_prime[tau] = 1.0
        
        threshold = self.params['confidence_threshold']
        candidates = []
        
        for tau in range(tau_min, len(d_prime) - 1):
            if d_prime[tau] < threshold and d_prime[tau] < d_prime[tau-1] and d_prime[tau] < d_prime[tau+1]:
                if tau > 0 and tau < len(d_prime) - 1:
                    x0, x1, x2 = d_prime[tau-1], d_prime[tau], d_prime[tau+1]
                    denom = x0 - 2*x1 + x2
                    if abs(denom) > 1e-10:
                        tau_refined = tau + 0.5 * (x0 - x2) / denom
                    else:
                        tau_refined = tau
                else:
                    tau_refined = tau
                
                f0 = self.sample_rate / tau_refined
                confidence = 1.0 - d_prime[tau]
                candidates.append((f0, confidence, tau_refined))
        
        if not candidates:
            return 0.0, 0.0
            
        best_candidate = max(candidates, key=lambda x: x[1])
        return best_candidate[0], best_candidate[1]
    
    def freq_to_midi(self, freq):
        if freq <= 0:
            return 0
        return 69 + 12 * np.log2(freq / 440.0)
    
    def midi_to_freq(self, midi):
        return 440.0 * (2 ** ((midi - 69) / 12))
    
    def find_target_note(self, f0):
        if f0 <= 0:
            return f0
            
        midi = self.freq_to_midi(f0)
        key = self.params['key']
        scale = self.params['scale']
        
        midi_in_scale = (midi - key) % 12
        distances = [abs(midi_in_scale - note) for note in scale]
        distances += [abs(midi_in_scale - (note - 12)) for note in scale]
        distances += [abs(midi_in_scale - (note + 12)) for note in scale]
        
        min_idx = np.argmin(distances)
        if min_idx < len(scale):
            target_note = scale[min_idx]
        elif min_idx < 2 * len(scale):
            target_note = scale[min_idx - len(scale)] - 12
        else:
            target_note = scale[min_idx - 2*len(scale)] + 12
        
        target_midi = int(midi / 12) * 12 + key + target_note
        return self.midi_to_freq(target_midi)
    
    def psola_pitch_shift(self, x, ratio):
        if ratio <= 0 or abs(ratio - 1.0) < 0.001:
            return x
            
        output = np.zeros_like(x)
        
        if hasattr(self, 'psola_phase'):
            phase = self.psola_phase
        else:
            phase = 0.0
            
        hop_analysis = int(self.block_size * 0.25)
        hop_synthesis = int(hop_analysis / ratio)
        
        window = np.hanning(hop_analysis * 2)
        
        for i in range(0, len(x) - hop_analysis * 2, hop_synthesis):
            if phase + hop_analysis * 2 >= len(x):
                break
                
            grain = x[int(phase):int(phase) + hop_analysis * 2] * window
            
            start_idx = min(i, len(output) - len(grain))
            end_idx = start_idx + len(grain)
            
            if end_idx <= len(output):
                output[start_idx:end_idx] += grain
                
            phase += hop_analysis
        
        self.psola_phase = phase % len(x)
        return output
    
    def simple_pitch_shift(self, x, ratio):
        if ratio <= 0 or abs(ratio - 1.0) < 0.001:
            return x
        
        n = len(x)
        fft_x = np.fft.fft(x)
        
        shifted_fft = np.zeros_like(fft_x)
        
        for i in range(n // 2):
            new_i = int(i * ratio)
            if new_i < n // 2:
                shifted_fft[new_i] = fft_x[i]
                shifted_fft[n - new_i - 1] = fft_x[n - i - 1]
        
        output = np.real(np.fft.ifft(shifted_fft))
        return output.astype(np.float32)
    
    def audio_callback(self, indata, outdata, frames, time, status):
        input_frame = indata[:, 0].astype(np.float32) if indata.shape[1] > 1 else indata.flatten()
        
        self.analysis_buffer.extend(input_frame)
        
        processed = self.preprocess(input_frame)
        
        if len(self.analysis_buffer) >= 2048:
            analysis_frame = np.array(list(self.analysis_buffer)[-2048:])
            f0, confidence = self.yin_pitch_detect(analysis_frame)
            self.current_f0 = f0
            self.current_confidence = confidence
        
        if self.current_confidence > 0.2 and self.current_f0 > 50:
            target_f0 = self.find_target_note(self.current_f0)
            self.target_ratio = target_f0 / self.current_f0 if self.current_f0 > 0 else 1.0
        else:
            self.target_ratio = 1.0
            
        alpha = self.params['retune_speed'] 
        self.smoothed_ratio = alpha * self.target_ratio + (1 - alpha) * self.smoothed_ratio
        
        rms = np.sqrt(np.mean(processed**2))
        if not self.params['bypass'] and rms > 0.005 and abs(self.smoothed_ratio - 1.0) > 0.01:
            shifted = self.simple_pitch_shift(processed, self.smoothed_ratio)
        else:
            shifted = processed
            
        strength = self.params['strength']
        output_frame = strength * shifted + (1 - strength) * processed
        
        output_frame = np.clip(output_frame, -0.8, 0.8)
        
        if outdata.ndim == 1:
            outdata[:] = output_frame
        else:
            outdata[:, 0] = output_frame
            if outdata.shape[1] == 2:
                outdata[:, 1] = output_frame
    
    def start(self):
        try:
            devices = sd.query_devices()
            if len(devices) == 0:
                print("No audio devices found - running in demo mode")
                return
                
            self.running = True
            self.stream = sd.Stream(
                callback=self.audio_callback,
                channels=1,
                samplerate=self.sample_rate,
                blocksize=512,
                dtype=np.float32,
                latency='low'
            )
            self.stream.start()
            print("Auto-Tune engine started")
            
        except Exception as e:
            print(f"Could not start audio stream: {e}")
            self.running = True
        
    def stop(self):
        self.running = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
        print("Auto-Tune engine stopped")
        
    def set_key(self, key):
        self.params['key'] = key % 12
        
    def set_scale(self, scale_name):
        scales = {
            'major': [0, 2, 4, 5, 7, 9, 11],
            'minor': [0, 2, 3, 5, 7, 8, 10],
            'chromatic': list(range(12)),
            'pentatonic': [0, 2, 4, 7, 9]
        }
        if scale_name in scales:
            self.params['scale'] = scales[scale_name]
            
    def set_strength(self, strength):
        self.params['strength'] = max(0.0, min(1.0, strength))
        
    def set_retune_speed(self, speed):
        self.params['retune_speed'] = max(0.001, min(0.2, speed))
        
    def get_status(self):
        return {
            'f0': self.current_f0,
            'confidence': self.current_confidence,
            'ratio': self.smoothed_ratio,
            'target_note': self.freq_to_midi(self.current_f0 * self.target_ratio) if self.current_f0 > 0 else 0
        }

class ControlInterface:
    def __init__(self, engine):
        self.engine = engine
        self.key_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        self.key_map = {'1': 0, '2': 2, '3': 4, '4': 5, '5': 7, '6': 9, '7': 11}
        
        self.commands = {
            'q': self.quit,
            'm': lambda: self.set_scale('major'),
            'n': lambda: self.set_scale('minor'), 
            'c': lambda: self.set_scale('chromatic'),
            'p': lambda: self.set_scale('pentatonic'),
            '+': lambda: self.adjust_strength(0.1),
            '-': lambda: self.adjust_strength(-0.1),
            '>': lambda: self.adjust_speed(0.01),
            '<': lambda: self.adjust_speed(-0.01),
            'b': self.toggle_bypass,
            's': self.show_status
        }
        
        self.running = True
    
    def set_key(self, key_num):
        self.engine.set_key(self.key_map[key_num])
        print(f"Key set to {self.key_names[self.engine.params['key']]}")
    
    def set_scale(self, scale_name):
        self.engine.set_scale(scale_name)
        print(f"Scale: {scale_name.title()}")
    
    def adjust_strength(self, delta):
        new_val = self.engine.params['strength'] + delta
        self.engine.set_strength(new_val)
        print(f"Strength: {self.engine.params['strength']:.1f}")
    
    def adjust_speed(self, delta):
        new_val = self.engine.params['retune_speed'] + delta
        self.engine.set_retune_speed(new_val)
        print(f"Retune speed: {self.engine.params['retune_speed']:.3f}")
    
    def toggle_bypass(self):
        self.engine.params['bypass'] = not self.engine.params['bypass']
        print(f"Bypass: {'ON' if self.engine.params['bypass'] else 'OFF'}")
    
    def show_status(self):
        status = self.engine.get_status()
        print(f"F0: {status['f0']:.1f}Hz, Confidence: {status['confidence']:.2f}")
        print(f"Ratio: {status['ratio']:.3f}, Target MIDI: {status['target_note']:.1f}")
    
    def quit(self):
        self.running = False
        return False
    
    def show_help(self):
        print("Set key (C, D, E, F, G, A, B)")
        print("m: Major, n: Minor, c: Chromatic, p: Pentatonic")
        print("+/-: Adjust strength, </> : Adjust retune speed")
        print("b: Toggle bypass, s: Show status, q: Quit")
    
    def run(self):
        self.show_help()
        
        while self.running:
            try:
                cmd = input().strip().lower()
                
                if cmd in self.key_map:
                    self.set_key(cmd)
                elif cmd in self.commands:
                    result = self.commands[cmd]()
                    if result is False:
                        break
                elif cmd == 'h':
                    self.show_help()
                
            except KeyboardInterrupt:
                break

def main():
    engine = AutoTuneEngine()
    interface = ControlInterface(engine)
    
    try:
        engine.start()
        interface.run()
    except KeyboardInterrupt:
        print("Shutting down...")
    finally:
        engine.stop()

if __name__ == "__main__":
    main()