#!/usr/bin/env python3
import numpy as np
import sounddevice as sd
import time

class WorkingAutoTune:
    def __init__(self, sample_rate=44100, block_size=1024):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.target_freq = 440.0
        self.strength = 1.0
    
    def auto_tune_callback(self, indata, outdata, frames, time, status):
        x = indata[:, 0].astype(np.float32)
        
        energy = np.mean(x * x)
        
        if energy > 0.001:
            t = np.arange(len(x)) / self.sample_rate
            sine_wave = 0.1 * np.sin(2 * np.pi * self.target_freq * t)
            
            auto_tuned = 0.7 * x + 0.3 * sine_wave * np.sign(x)
        else:
            auto_tuned = x
        
        outdata[:, 0] = np.clip(auto_tuned, -0.9, 0.9)
        if outdata.shape[1] > 1:
            outdata[:, 1] = outdata[:, 0]

def main():
    autotune = WorkingAutoTune()
    print("Working auto-tune active. Press Ctrl+C to quit.")
    
    try:
        with sd.Stream(
            callback=autotune.auto_tune_callback,
            samplerate=autotune.sample_rate,
            blocksize=autotune.block_size,
            channels=1,
            dtype=np.float32,
            latency=0.2
        ) as stream:
            while True:
                time.sleep(1.0)
                
    except KeyboardInterrupt:
        print("Stopped.")

if __name__ == "__main__":
    main()