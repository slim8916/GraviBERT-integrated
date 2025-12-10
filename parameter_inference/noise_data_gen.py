import numpy as np
import os
#----------------------------------------------------------#
from noise_data_gen_v2 import generate_target_snr_dataset 

if __name__ == "__main__":

    # parameter space (we consider here only noise waveforms)
    m1_range = np.unique(np.linspace(5, 150, 30))#np.unique(np.linspace(5, 150, 10))
    m2_range = np.unique(np.linspace(5, 150, 30))#np.unique(np.linspace(5, 150, 10))
    spin_range = np.unique(np.linspace(-0.4, 0.4, 15)) #np.unique(np.linspace(-0.4, 0.4, 10))

    target_snr_value = 30.0                 
    initial_distance_guess_mpc = 500    # This number is arbitrary because the distance will be scaled according to SNR 
    
    sampling_rate_hz = 4096                 
    f_cutoff_hz = 20                      
    
    sensitivity_file_path = "ETB_PSD.txt"   
    approximant_type = "SEOBNRv4"  # Waveform approximant: "SEOBNRv4", "IMRPhenomD", etc.
    detector_type = "LIGO"  # "LIGO" or "ET"
                                            
    random_seed_start = 2024                
    
    output_directory_name = f"dataset_snr{int(target_snr_value)}_100000_repro" 


    print(f"Target SNR: {target_snr_value}")
    print(f"Detector: {detector_type}")
    print(f"Approximant: {approximant_type}")
    print(f"Folder: {output_directory_name}")

    generated_results = generate_target_snr_dataset(
        m1_range=m1_range,
        m2_range=m2_range,
        spin_range=spin_range,
        target_snr_value=target_snr_value,
        initial_distance_guess=initial_distance_guess_mpc,
        f_cutoff=f_cutoff_hz,
        sampling_rate=sampling_rate_hz,
        sensitivity_file=sensitivity_file_path,
        approximant=approximant_type,
        random_seed_base=random_seed_start,
        output_dir=output_directory_name,
        verbose_waveform=False,
        detector_type=detector_type,
        batch_size=1000  # Save every 1000 waveforms to prevent memory overflow
    )