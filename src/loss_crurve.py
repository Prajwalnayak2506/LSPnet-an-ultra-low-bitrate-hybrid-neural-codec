import os
import re
import matplotlib.pyplot as plt

def extract_losses(file_path, losses_dict):
    if not os.path.exists(file_path):
        print(f"  [Warning] File not found: {file_path}")
        return
    
    with open(file_path, 'r') as f:
        for line in f:
            # Look for the exact end-of-epoch summary line
            # Example: [epoch 24] train=1.5275 val=1.4954
            match = re.search(r'\[epoch\s+(\d+)\]\s+train=([nan\d.]+)\s+val=([nan\d.]+)', line)
            if match:
                epoch = int(match.group(1))
                
                # Handle potential 'nan' values safely
                train_val = match.group(2)
                val_val = match.group(3)
                
                if train_val != 'nan' and val_val != 'nan':
                    losses_dict[epoch] = {
                        'train': float(train_val),
                        'val': float(val_val)
                    }

def main():
    # Your two log files
    log1 = "/home/prajwal/EE679_project_duplicate/src/train_log.out"
    log2 = "/home/prajwal/EE679_project_duplicate/train_resume.log"
    
    # Dictionary to hold our data (handles duplicates automatically)
    losses = {}
    
    print("Parsing logs...")
    extract_losses(log1, losses)
    extract_losses(log2, losses)
    
    if not losses:
        print("No loss data found. Check your file paths!")
        return
        
    # Sort the data by epoch number
    epochs = sorted(losses.keys())
    train_losses = [losses[e]['train'] for e in epochs]
    val_losses = [losses[e]['val'] for e in epochs]
    
    print(f"Successfully extracted {len(epochs)} epochs of data.")
    print(f"Missing epochs will be bridged automatically.")

    # Create the plot
    plt.figure(figsize=(10, 6))
    
    # Plot lines with markers
    plt.plot(epochs, train_losses, marker='o', markersize=4, linestyle='-', color='#1f77b4', label='Train Loss')
    plt.plot(epochs, val_losses, marker='s', markersize=4, linestyle='-', color='#ff7f0e', label='Validation Loss')
    
    # Styling
    plt.title('LSPnet Training Progress (Epoch 1 - 50)', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Joint Loss (STFT + CrossEntropy)', fontsize=12)
    
    # Set x-ticks to show every 5 epochs clearly
    plt.xticks(range(0, 55, 5))
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=12)
    
    # Save the figure
    out_path = "/home/prajwal/EE679_project_duplicate/src/loss_curve.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved loss curve to: {out_path}")

if __name__ == "__main__":
    main()