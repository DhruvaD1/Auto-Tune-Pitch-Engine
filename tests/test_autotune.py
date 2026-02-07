#!/usr/bin/env python3
import numpy as np
from autotune_engine import AutoTuneEngine
import time

def test_pitch_detection():
    engine = AutoTuneEngine()
    
    sample_rate = 48000
    duration = 0.5
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    test_frequencies = [110, 220, 440]
    
    for freq in test_frequencies:
        signal = np.sin(2 * np.pi * freq * t)
        signal += 0.1 * np.random.normal(0, 1, len(signal))
        
        detected_f0, confidence = engine.yin_pitch_detect(signal)
        error_cents = 1200 * np.log2(detected_f0 / freq) if detected_f0 > 0 else float('inf')
        
        print(f"{freq}Hz -> {detected_f0:.1f}Hz, error: {error_cents:.1f} cents")

def test_note_mapping():
    engine = AutoTuneEngine()
    
    test_cases = [(440.0, 440.0), (445.0, 440.0), (415.0, 440.0), (466.16, 493.88)]
    
    for input_freq, expected_freq in test_cases:
        target_freq = engine.find_target_note(input_freq)
        print(f"{input_freq:.1f}Hz -> {target_freq:.1f}Hz")

def test_pitch_shifting():
    engine = AutoTuneEngine()
    
    sample_rate = 48000
    duration = 0.1
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    input_freq = 220
    signal = np.sin(2 * np.pi * input_freq * t)
    
    ratios = [0.5, 1.0, 2.0]
    
    for ratio in ratios:
        shifted = engine.psola_pitch_shift(signal, ratio)
        print(f"Ratio {ratio}: length {len(shifted)}")

def performance_test():
    engine = AutoTuneEngine()
    
    block_size = 1024
    sample_rate = 48000
    num_blocks = 100
    
    for _ in range(4):
        dummy_data = np.random.normal(0, 0.1, block_size).astype(np.float32)
        engine.analysis_buffer.extend(dummy_data)
    
    start_time = time.time()
    
    for i in range(num_blocks):
        input_block = np.random.normal(0, 0.1, block_size).astype(np.float32)
        engine.analysis_buffer.extend(input_block)
        processed = engine.preprocess(input_block)
        
        if len(engine.analysis_buffer) >= 2048:
            analysis_frame = np.array(list(engine.analysis_buffer)[-2048:])
            f0, confidence = engine.yin_pitch_detect(analysis_frame)
            engine.current_f0 = f0
            engine.current_confidence = confidence
        
        if engine.current_confidence > 0.3 and engine.current_f0 > 0:
            target_f0 = engine.find_target_note(engine.current_f0)
            engine.target_ratio = target_f0 / engine.current_f0 if engine.current_f0 > 0 else 1.0
        else:
            engine.target_ratio = 1.0
            
        alpha = engine.params['retune_speed']
        engine.smoothed_ratio = alpha * engine.target_ratio + (1 - alpha) * engine.smoothed_ratio
        
        if abs(engine.smoothed_ratio - 1.0) > 0.01:
            shifted = engine.psola_pitch_shift(processed, engine.smoothed_ratio)
        else:
            shifted = processed
    
    end_time = time.time()
    total_time = end_time - start_time
    audio_time = num_blocks * block_size / sample_rate
    real_time_factor = audio_time / total_time
    
    print(f"Real-time factor: {real_time_factor:.1f}x")

def main():
    try:
        test_pitch_detection()
        test_note_mapping()
        test_pitch_shifting()
        performance_test()
        print("Tests complete")
        
    except ImportError as e:
        print(f"Missing dependency: {e}")
    except Exception as e:
        print(f"Test failed: {e}")

if __name__ == "__main__":
    main()