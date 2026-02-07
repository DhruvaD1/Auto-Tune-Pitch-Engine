#!/usr/bin/env python3
import numpy as np
import sounddevice as sd
import time

class DistortedVoice:
    def __init__(self, sample_rate=44100, block_size=1024):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.distortion_level = 3.0
        self.bit_crush = 8
    
    def distort_callback(self, indata, outdata, frames, time, status):
        try:
            x = indata[:, 0].astype(np.float32)
            energy = np.sqrt(np.mean(x**2))
            
            if energy > 0.01:
                gained = x * self.distortion_level
                distorted = np.tanh(gained)
                levels = 2 ** self.bit_crush
                crushed = np.round(distorted * levels) / levels
                output = 0.8 * crushed + 0.2 * x
            else:
                output = x
            
            output = np.clip(output, -0.9, 0.9)
            outdata[:, 0] = output
            if outdata.shape[1] > 1:
                outdata[:, 1] = output
                
        except Exception:
            outdata[:, 0] = indata[:, 0]
            if outdata.shape[1] > 1:
                outdata[:, 1] = indata[:, 0]

def main():
    distorter = DistortedVoice()
    print("Distorted voice effect active. Press Ctrl+C to quit.")
    
    try:
        with sd.Stream(
            callback=distorter.distort_callback,
            samplerate=distorter.sample_rate,
            blocksize=distorter.block_size,
            channels=1,
            dtype=np.float32,
            latency='low'
        ) as stream:
            while True:
                time.sleep(1.0)
                
    except KeyboardInterrupt:
        print("Stopped.")

if __name__ == "__main__":
    main()
