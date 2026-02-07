#!/usr/bin/env python3
import sounddevice as sd

try:
    devices = sd.query_devices()
    print(f'Found {len(devices)} audio devices:')
    for i, device in enumerate(devices):
        if device['max_input_channels'] > 0 or device['max_output_channels'] > 0:
            print(f'{i}: {device["name"]} - In: {device["max_input_channels"]}, Out: {device["max_output_channels"]}')
    
    print(f'Default input device: {sd.default.device[0]}')
    print(f'Default output device: {sd.default.device[1]}')
    
except Exception as e:
    print(f'Error: {e}')