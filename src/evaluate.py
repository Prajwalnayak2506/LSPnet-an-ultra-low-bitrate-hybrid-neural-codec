import os
import soundfile as sf
import numpy as np
from pesq import pesq
from pystoi import stoi

def main():
    # 1. Define your reference file (the original, uncompressed WAV)
    # CHANGE THIS to point to the actual input file you used to generate these!
    ref_file = "/home/prajwal/EE679_project_duplicate/src/input.wav"

    # 2. Your list of reconstructed files
    base_dir = "/home/prajwal/EE679_project_duplicate/src/"
    deg_files = [
        "reconstructed_15epoch.wav",
        "reconstructed_20epoch.wav",
        "reconstructed_25epoch.wav",
        "reconstructed_30epoch.wav",
        "reconstructed_34epoch.wav",
        "reconstructed_43epoch.wav",
        "reconstructed_50epoch.wav"
    ]

    print(f"\nEvaluating against: {os.path.basename(ref_file)}")
    print("=" * 40)
    print(f"{'Epoch':<10} | {'PESQ (NB)':<12} | {'STOI':<10}")
    print("-" * 40)

    # Load the reference audio
    ref_audio, ref_sr = sf.read(ref_file)

    for deg_name in deg_files:
        deg_path = os.path.join(base_dir, deg_name)
        
        if not os.path.exists(deg_path):
            print(f"Missing: {deg_name}")
            continue
            
        # Load the degraded (reconstructed) audio
        deg_audio, deg_sr = sf.read(deg_path)
        
        # 3. Sanity check: Codec2 runs at 8kHz. PESQ 'nb' strictly requires 8000 Hz.
        if ref_sr != 8000 or deg_sr != 8000:
            raise ValueError(f"Sample rates must be 8000 Hz. Ref: {ref_sr}, Deg: {deg_sr}")
        
        # 4. Align lengths
        # Codec2 framing (and neural net batching) sometimes drops the last few milliseconds.
        # STOI and PESQ will crash if the arrays are not the exact same length.
        min_len = min(len(ref_audio), len(deg_audio))
        ref_align = ref_audio[:min_len]
        deg_align = deg_audio[:min_len]
        
        # 5. Calculate STOI
        stoi_score = stoi(ref_align, deg_align, ref_sr, extended=False)
        
        # 6. Calculate PESQ
        # We must use 'nb' (Narrowband) because our audio is 8000 Hz. 
        # 'wb' (Wideband) requires 16000 Hz.
        try:
            pesq_score = pesq(ref_sr, ref_align, deg_align, 'nb')
        except Exception as e:
            # PESQ can throw an error if the audio is complete silence or pure noise
            pesq_score = float('nan') 
            
        # Extract epoch number for clean printing
        epoch_num = deg_name.split('_')[1].replace('epoch.wav', '')
        
        print(f"Epoch {epoch_num:<4} | {pesq_score:<12.4f} | {stoi_score:<10.4f}")
        
    print("=" * 40)

if __name__ == "__main__":
    main()