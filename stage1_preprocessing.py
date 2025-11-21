import os
import numpy as np
import soundfile as sf

# Function to convert .dat file to audio
def convert_dat_to_audio(dat_file_path, output_file_path, sample_rate=16000):
    with open(dat_file_path, 'rb') as file:
        data = file.read()
    audio_data = np.frombuffer(data, dtype=np.int16)  # Adjust dtype if needed
    sf.write(output_file_path, audio_data, sample_rate)

# Define your folder paths
input_folder = r'E:\1.BE Project\voice-icar-federico-ii-database-1.0.0'  # Input folder with .dat files
output_folder = r'E:\1.BE Project\Pre-processing OUTPUT'  # Output folder for .wav files

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Iterate through all .dat files in the input folder
for filename in os.listdir(input_folder):
    if filename.endswith('.dat'):
        dat_file_path = os.path.join(input_folder, filename)
        output_file_path = os.path.join(output_folder, f'{os.path.splitext(filename)[0]}.wav')
        
        # Convert .dat to .wav
        convert_dat_to_audio(dat_file_path, output_file_path)
        print(f'Converted {filename} to {output_file_path}')


