import re
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------
# Put the exact name of your text file here!
LOG_FILE_NAME = "training_log.txt" 
OUTPUT_IMAGE = "loss_curve.png"

def main():
    print(f"Reading logs from {LOG_FILE_NAME}...")
    
    # This Regex perfectly matches your format: 
    # Epoch [30/50] | File [34/34] | Prog: 78.6% | Total: 1.5909 (CE: 2.9427, STFT: 0.2390)
    pattern = re.compile(r"Epoch \[(\d+)/\d+\].*Total: ([\d.]+) \(CE: ([\d.]+), STFT: ([\d.]+)\)")

    epoch_ce = defaultdict(list)
    epoch_stft = defaultdict(list)
    epoch_total = defaultdict(list)

    # 1. Parse the text file
    try:
        with open(LOG_FILE_NAME, 'r') as f:
            for line in f:
                match = pattern.search(line)
                if match:
                    epoch = int(match.group(1))
                    total = float(match.group(2))
                    ce = float(match.group(3))
                    stft = float(match.group(4))

                    epoch_total[epoch].append(total)
                    epoch_ce[epoch].append(ce)
                    epoch_stft[epoch].append(stft)
    except FileNotFoundError:
        print(f"[ERROR] Could not find {LOG_FILE_NAME}. Check the filename!")
        return

    if not epoch_total:
        print("[ERROR] Found the file, but couldn't parse any logs. Check the format!")
        return

    # 2. Calculate the average loss for each epoch
    epochs = sorted(list(epoch_total.keys()))
    avg_total = [np.mean(epoch_total[e]) for e in epochs]
    avg_ce = [np.mean(epoch_ce[e]) for e in epochs]
    avg_stft = [np.mean(epoch_stft[e]) for e in epochs]

    # 3. Plot the data
    plt.figure(figsize=(10, 6))
    
    # Plot Total Loss as a bold line
    plt.plot(epochs, avg_total, label='Total Loss', color='black', linewidth=2.5, marker='o')
    # Plot CE and STFT as dashed/lighter lines underneath
    plt.plot(epochs, avg_ce, label='Cross Entropy (CE)', color='blue', linestyle='--', alpha=0.7)
    plt.plot(epochs, avg_stft, label='Spectral (STFT)', color='red', linestyle='-.', alpha=0.7)

    # Styling
    plt.title("LSPnet Training Loss vs. Epochs", fontsize=16, fontweight='bold')
    plt.xlabel("Epoch", fontsize=14)
    plt.ylabel("Average Loss", fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    # 4. Save the image
    plt.savefig(OUTPUT_IMAGE, dpi=300)
    print(f"\n[SUCCESS] Parsed {len(epochs)} epochs! Graph saved to {OUTPUT_IMAGE}")

if __name__ == "__main__":
    main()