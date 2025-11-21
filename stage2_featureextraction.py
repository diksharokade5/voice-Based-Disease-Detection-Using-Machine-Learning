import os
import numpy as np
import pandas as pd
import librosa

# Function to extract various audio features
def extract_audio_features(audio_file_path):
    # Load the audio file
    y, sr = librosa.load(audio_file_path, sr=None)

    # Calculate features
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=10)
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    chroma_stft = np.mean(librosa.feature.chroma_stft(y=y, sr=sr))
    zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(y=y))
    
    # Pitch extraction
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
    pitch = np.mean(pitches[pitches > 0])  # Average pitch
    harmonic = np.mean(librosa.effects.hpss(y)[0])  # Harmonic component

    # Jitter and Shimmer (placeholder values)
    jitter = np.mean(librosa.feature.rms(y=y))  # Replace with actual Jitter calculation
    shimmer = np.mean(librosa.feature.rms(y=y))  # Replace with actual Shimmer calculation

    # Compile all features into a dictionary
    features = {
        'Spectral Centroid': spectral_centroid,
        'Chroma Features': chroma_stft,
        'Zero-Crossing Rate': zero_crossing_rate,
        'Pitch': pitch,
        'Harmonic': harmonic,
        'Jitter': jitter,
        'Shimmer': shimmer
    }

    # Add MFCCs to features
    for i, mfcc in enumerate(mfccs):
        features[f'MFCC_{i+1}'] = np.mean(mfcc)

    return features

# Define the folder containing .wav files and output CSV path
output_folder = r'E:\1.BE Project\Pre-processing OUTPUT'  # Folder with .wav files
output_csv_file = 'audio_features_output.csv'  # Output CSV file path

# List to hold all features data
all_features_data = []

# Iterate through all .wav files in the output folder
for filename in os.listdir(output_folder):
    if filename.endswith('.wav'):
        audio_file_path = os.path.join(output_folder, filename)
        
        # Extract features
        features = extract_audio_features(audio_file_path)
        
        # Append to the list
        all_features_data.append(features)

# Create a DataFrame from the list of features data
features_df = pd.DataFrame(all_features_data)

# Save all features to a single CSV file
features_df.to_csv(output_csv_file, index=False)
print(f'Saved all audio features to {output_csv_file}')

