#!/usr/bin/env python3
import numpy as np
import sounddevice as sd
import time

class RoboticVoice:
    def __init__(self, sample_rate=44100, block_size=1024):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.robot_freq = 440.0
        self.phase = 0.0
    
    def robotize_callback(self, indata, outdata, frames, time, status):
        x = indata[:, 0].astype(np.float32)
        energy = np.sqrt(np.mean(x**2))
        
        if energy > 0.01:
            t = np.arange(len(x)) / self.sample_rate
            carrier = np.sin(2 * np.pi * self.robot_freq * t + self.phase)
            robot_voice = x * carrier
            output = 0.8 * robot_voice + 0.2 * x
            self.phase += 2 * np.pi * self.robot_freq * len(x) / self.sample_rate
            self.phase = self.phase % (2 * np.pi)
        else:
            output = x
        
        outdata[:, 0] = np.clip(output, -0.9, 0.9)
        if outdata.shape[1] > 1:
            outdata[:, 1] = outdata[:, 0]

def main():
    robot = RoboticVoice()
    print("Robotic voice effect active. Press Ctrl+C to quit.")
    
    try:
        with sd.Stream(
            callback=robot.robotize_callback,
            samplerate=robot.sample_rate,
            blocksize=robot.block_size,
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
