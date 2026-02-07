#!/usr/bin/env python3
import numpy as np
import sounddevice as sd
import time

class SimpleAutoTune:
    def __init__(self, sample_rate=44100, block_size=2048):
        self.sample_rate = sample_rate
        self.block_size = block_size
        
        # Musical notes in Hz (chromatic scale)
        self.notes = [
            82.41, 87.31, 92.50, 98.00, 103.83, 110.00, 116.54, 123.47,
            130.81, 138.59, 146.83, 155.56, 164.81, 174.61, 185.00, 196.00,
            207.65, 220.00, 233.08, 246.94, 261.63, 277.18, 293.66, 311.13,
            329.63, 349.23, 369.99, 392.00, 415.30, 440.00, 466.16, 493.88,
            523.25, 554.37, 587.33, 622.25, 659.25, 698.46, 739.99, 783.99
        ]
        
        self.strength = 0.6  # 60% correction - more natural
        self.smoothing = 0.8  # Smooth pitch changes
        self.last_ratio = 1.0
        
        # Pitch detection
        self.min_period = int(sample_rate / 800)
        self.max_period = int(sample_rate / 80)
        
        print("Natural Auto-Tune initialized")
        print("Will correct pitch to nearest musical notes")
    
    def autocorr_pitch_detect(self, signal):
        # Simple autocorrelation pitch detection
        if len(signal) < self.max_period:
            return 0.0
            
        # Normalize signal
        signal = signal - np.mean(signal)
        
        # Autocorrelation
        autocorr = np.correlate(signal, signal, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        
        # Find peak in valid range
        valid_autocorr = autocorr[self.min_period:self.max_period]
        if len(valid_autocorr) == 0:
            return 0.0
            
        peak_idx = np.argmax(valid_autocorr) + self.min_period
        
        if peak_idx > 0:
            detected_freq = self.sample_rate / peak_idx
            return detected_freq
        return 0.0
    
    def simple_pitch_shift(self, signal, ratio):
        if abs(ratio - 1.0) < 0.01:
            return signal
            
        # Time-domain pitch shifting using simple resampling
        n = len(signal)
        new_length = int(n / ratio)
        
        # Resample to change pitch
        indices = np.linspace(0, n-1, new_length)
        resampled = np.interp(indices, np.arange(n), signal)
        
        # Pad or truncate to original length
        if len(resampled) < n:
            # Pad with repetition
            reps = (n // len(resampled)) + 1
            resampled = np.tile(resampled, reps)[:n]
        else:
            resampled = resampled[:n]
            
        return resampled
    
    def find_nearest_note(self, frequency):
        # Find the closest musical note
        if frequency <= 0:
            return frequency
        
        distances = [abs(frequency - note) for note in self.notes]
        nearest_idx = np.argmin(distances)
        return self.notes[nearest_idx]
    
    def gentle_pitch_shift(self, signal, ratio):
        # More gentle pitch shifting that preserves voice characteristics
        if abs(ratio - 1.0) < 0.05:  # Don't shift if close enough
            return signal
            
        # Simple overlap-add method for smoother results
        n = len(signal)
        hop = n // 4
        window = np.hanning(hop * 2)
        
        output = np.zeros_like(signal)
        
        for i in range(0, n - hop, hop):
            # Extract grain
            grain_start = int(i / ratio)
            grain_end = min(grain_start + len(window), n)
            
            if grain_end - grain_start > 0:
                grain = signal[grain_start:grain_end]
                if len(grain) < len(window):
                    grain = np.pad(grain, (0, len(window) - len(grain)))
                else:
                    grain = grain[:len(window)]
                
                # Apply window and add to output
                windowed = grain * window
                end_idx = min(i + len(windowed), n)
                output[i:end_idx] += windowed[:end_idx-i]
        
        return output
    
    def process_audio(self, indata, outdata, frames, time, status):
        try:
            # Handle status errors gracefully
            if status:
                pass  # Continue processing despite ALSA warnings
                
            # Get mono input
            input_signal = indata[:, 0] if indata.shape[1] > 0 else indata.flatten()
            
            # Check if we have enough energy to process
            rms = np.sqrt(np.mean(input_signal**2))
            
            if rms > 0.03:  # Even higher threshold for stability
                # Detect current pitch
                detected_freq = self.autocorr_pitch_detect(input_signal)
                
                if detected_freq > 150 and detected_freq < 500:  # Even tighter range
                    # Find nearest musical note
                    target_freq = self.find_nearest_note(detected_freq)
                    ratio = target_freq / detected_freq
                    
                    # More aggressive smoothing to prevent artifacts
                    self.last_ratio = 0.9 * self.last_ratio + 0.1 * ratio
                    
                    # Apply gentle pitch shifting
                    shifted = self.gentle_pitch_shift(input_signal, self.last_ratio)
                    
                    # Mix with original for natural sound
                    output_signal = self.strength * shifted + (1 - self.strength) * input_signal
                    
                    # Less frequent printing to reduce processing overhead
                    if abs(detected_freq - target_freq) > 10:
                        print(f"Correcting {detected_freq:.1f}Hz -> {target_freq:.1f}Hz")
                else:
                    # No valid pitch detected, pass through
                    output_signal = input_signal
            else:
                # No signal, pass through
                output_signal = input_signal
            
            # Gentle limiting
            output_signal = np.clip(output_signal, -0.6, 0.6)
            
            # Output
            if outdata.ndim == 1:
                outdata[:] = output_signal
            else:
                outdata[:, 0] = output_signal
                if outdata.shape[1] == 2:
                    outdata[:, 1] = output_signal
                    
        except Exception as e:
            # Fallback: pass input to output on any error
            if indata.shape == outdata.shape:
                outdata[:] = indata
            else:
                outdata[:, 0] = indata[:, 0] if indata.shape[1] > 0 else indata.flatten()
                if outdata.shape[1] == 2:
                    outdata[:, 1] = outdata[:, 0]

def main():
    autotune = SimpleAutoTune()
    
    print("\n=== NATURAL AUTO-TUNE ===")
    print("This will gently correct your voice to musical notes")
    print("60% correction strength for natural sound")
    print("Speak/sing and hear the subtle pitch correction!")
    print("Press Ctrl+C to quit")
    
    try:
        with sd.Stream(
            callback=autotune.process_audio,
            samplerate=autotune.sample_rate,
            blocksize=autotune.block_size,
            channels=1,
            dtype=np.float32,
            latency='low'
        ) as stream:
            print("Auto-tune active! Speak into microphone...")
            while True:
                time.sleep(0.1)
                
    except KeyboardInterrupt:
        print("\nAuto-tune stopped!")

if __name__ == "__main__":
    main()