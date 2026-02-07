#!/usr/bin/env python3
import numpy as np
import sounddevice as sd
import time
from collections import deque

class StableAutoTune:
    def __init__(self, sample_rate=44100, block_size=4096):
        self.sample_rate = sample_rate
        self.block_size = block_size
        
        self.notes = [130.81, 146.83, 164.81, 174.61, 196.00, 220.00, 246.94, 
                     261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25]
        
        self.strength = 0.8
        self.last_freq = 440.0
        self.smoothing = 0.3
    
    def quick_pitch_detect(self, signal):
        if len(signal) < 100:
            return self.last_freq
            
        zero_crossings = np.where(np.diff(np.sign(signal)))[0]
        if len(zero_crossings) < 4:
            return self.last_freq
            
        periods = np.diff(zero_crossings)
        if len(periods) == 0:
            return self.last_freq
            
        avg_period = np.median(periods) * 2
        if avg_period > 0:
            freq = self.sample_rate / avg_period
            if 100 < freq < 600:
                return freq
                
        return self.last_freq
    
    def find_closest_note(self, freq):
        distances = [abs(freq - note) for note in self.notes]
        return self.notes[np.argmin(distances)]
    
    def simple_shift(self, signal, ratio):
        if abs(ratio - 1.0) < 0.02:
            return signal
            
        n = len(signal)
        indices = np.arange(0, n-1, ratio)
        if len(indices) == 0:
            return signal
            
        shifted = np.interp(np.arange(n), indices, signal[:len(indices)])
        return shifted.astype(np.float32)
    
    def audio_callback(self, indata, outdata, frames, time, status):
        try:
            x = indata[:, 0].astype(np.float32)
            
            energy = np.mean(x * x)
            
            if energy > 0.001:
                freq = self.quick_pitch_detect(x)
                
                target = self.find_closest_note(freq)
                ratio = target / freq if freq > 0 else 1.0
                
                if abs(ratio - 1.0) > 0.02:
                    corrected = self.simple_shift(x, ratio)
                    output = self.strength * corrected + (1 - self.strength) * x
                else:
                    output = x
                    
                self.last_freq = freq
            else:
                output = x
                
            output = np.clip(output, -0.8, 0.8)
            outdata[:, 0] = output
            if outdata.shape[1] > 1:
                outdata[:, 1] = output
                
        except:
            outdata[:, 0] = indata[:, 0]
            if outdata.shape[1] > 1:
                outdata[:, 1] = indata[:, 0]

def main():
    autotune = StableAutoTune()
    print("Stable auto-tune active. Press Ctrl+C to quit.")
    
    try:
        with sd.Stream(
            callback=autotune.audio_callback,
            samplerate=autotune.sample_rate,
            blocksize=autotune.block_size,
            channels=1,
            dtype=np.float32,
            latency='high'
        ) as stream:
            while True:
                time.sleep(0.5)
                
    except KeyboardInterrupt:
        print("Stopped.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()