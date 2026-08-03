
"""
Gravitational Wave (GW) Data Generation Script

This script provides functions to generate synthetic gravitational wave time-series
data, inject it into simulated detector noise, and save the resulting datasets.

Key Features:
- Generate waveforms using different source parameters (masses, spins).
- Simulate noise for different detectors:
  - Advanced LIGO (using pycbc's built-in 'aLIGOZeroDetHighPower' PSD).
  - Einstein Telescope (using a custom, user-provided PSD file).
- Use fixed PSD noise generation by default, with the original buggy behavior
  available only through the explicit ``use_buggy_noise`` option.
- Scale waveforms to a specific target Signal-to-Noise Ratio (SNR).
- Includes timeouts for long-running waveform calculations to prevent hangs.
- Iterates over a grid of parameters to generate large datasets.
- Saves datasets in a combined HDF5 and CSV format for easy access:
  - `waveforms.h5`: Contains all time-series data.
  - `metadata.csv`: Contains all corresponding source parameters.
"""


import warnings
warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")
import os
import random
import shutil
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from concurrent.futures import ProcessPoolExecutor, as_completed
#----------------------------------------------------------#
from pycbc.waveform import get_td_waveform
from pycbc.filter import sigma, highpass
from pycbc.filter.matchedfilter import matched_filter
from pycbc.types import FrequencySeries, TimeSeries, zeros
from pycbc.noise import noise_from_psd
from pycbc.psd import aLIGOZeroDetHighPower
from pycbc.detector import Detector
import lal
import lalsimulation
from scipy import signal
#----------------------------------------------------------#
import signal as sig
from typing import Dict, Any, Optional
from tqdm import tqdm
from itertools import product
import pandas as pd
import h5py
import time

_PSD_CACHE = {}

def noise_from_psd_exact_length(length, delta_t, psd, seed=None):
    """
    Generate PSD-colored Gaussian noise with exactly ``length`` samples.

    PyCBC's noise_from_psd reconstructs an internal segment length as
    ``int(1 / delta_t / psd.delta_f)``. For some valid PSD/time-grid pairs this
    truncates to ``length - 1`` due to floating-point roundoff, which makes LAL
    reject the PSD/segment combination. Use the normal PyCBC path when it is
    safe; otherwise run the same algorithm with the requested length fixed.
    """
    reconstructed_length = int(1.0 / delta_t / psd.delta_f)

    if reconstructed_length == length:
        return noise_from_psd(length, delta_t, psd, seed=seed)

    noise_ts = TimeSeries(zeros(length), delta_t=delta_t)

    if seed is None:
        seed = np.random.randint(2**32)

    randomness = lal.gsl_rng("ranlux", int(seed))

    n = length // 2 + 1
    stride = length // 2

    if stride <= 0:
        raise ValueError("Noise length must be greater than 1")

    if n > len(psd):
        raise ValueError("PSD not compatible with requested delta_t")

    psd_lal = (psd[0:n]).lal()
    psd_lal.data.data[n - 1] = 0
    psd_lal.data.data[0] = 0

    segment = TimeSeries(zeros(length), delta_t=delta_t).lal()
    length_generated = 0

    lalsimulation.SimNoise(segment, 0, psd_lal, randomness)
    while length_generated < length:
        if (length_generated + stride) < length:
            noise_ts.data[length_generated:length_generated + stride] = segment.data.data[0:stride]
        else:
            remaining = length - length_generated
            noise_ts.data[length_generated:length] = segment.data.data[0:remaining]

        length_generated += stride
        lalsimulation.SimNoise(segment, stride, psd_lal, randomness)

    return noise_ts

class TimeoutException(Exception):
    """
    Custom exception for waveform generation timeouts.
    """
    pass

def timeout_handler(signum, frame):
    """
    Handler to raise a TimeoutException.
    """
    raise TimeoutException

sig.signal(sig.SIGALRM, timeout_handler)

def load_psd_from_file(filename, delta_f_new=0.5, min_freq=1e-6, max_freq=10000):
    
    """ 
    Loads PSD data from text file and returns back appropriately re-sampled PSD vs frequencies. 
    
    Parameters
    ----------
    filename: path tp PSD file
    delta_f_new: frequency spacing
    min_freq: Minimum frequency to consider
    max_freq: Maximum frequency to consider
        
    Returns
    -------
    delta_f_new: New frequency spacing 
    new_freqs: New frequency grid 
    psd_new: New PSD grid 
    """

    try:
        data = np.loadtxt(filename)
        freqs = data[:, 0]  # First column should be frequencies
        psd_values = data[:, 1]  # Second column should be PSD values
        
        # Filter out f=0 and any potential zero values in the PSD. # Ensure no None or NaN values
        mask = (freqs >= min_freq) & (psd_values > 0)
        freqs = freqs[mask]
        psd_values = psd_values[mask]
        if np.any(np.isnan(freqs)) or np.any(np.isnan(psd_values)):
            raise ValueError("File contains NaN values")
        
        # Create a proper frequency grid from min_freq to max_freq with delta_f_new spacing and interpolate onto a new frequency grid
        new_length = int((max_freq - min_freq) / delta_f_new) + 1
        new_freqs = np.linspace(min_freq, max_freq, new_length)
        interp_func = interp1d(freqs, psd_values, bounds_error=False, fill_value='extrapolate')
        new_psd_values = interp_func(new_freqs)
        psd_new = FrequencySeries(new_psd_values, delta_f=delta_f_new, epoch=min_freq)
        
        return delta_f_new, new_freqs, psd_new
        
    except Exception as e:
        print(f"Error loading PSD file: {str(e)}")
        raise

def generate_et_waveform(
       mass1=150.0, 
       mass2=100.0, 
       spin1z=0.0, 
       spin2z=0.0,
       distance=1000.0,
       target_snr=50.0,
       f_cutoff=5.0,
       sampling_rate=4096,
       approximant="SEOBNRv4",
       sensitivity_file="ETB_PSD.txt",
       random_seed=42,
       duration=None,
       delta_f=None,
       plot=False,
       verbose=False,
       use_buggy_noise=False
):
    """
    Generates gravitational waveform with Einstein Telescope noise using a custom file with a tabulated PSD for the ET.
    
    Parameters
    ----------
    duration : float, optional
        Duration of the waveform in seconds. If None, uses natural waveform duration.
    delta_f : float, optional  
        Frequency resolution in Hz. If None, uses natural frequency resolution from waveform.
    
    Notes: 
    - The code adjusts the distance to the source in order to match the desired SNR ( = target_snr).
    - In order to accelerate the computation, the interpolated PSD is saved to a cache file. 
    - Massses, spins, etc. are defined as usual.
    - The code returns a disctionary with the clean waveform, the noise, the noisy waveform, and other useful quantities. 
    
    """

    # Generate the waveform for given masses, spins, etc. 
    delta_t = 1.0 / sampling_rate
    
    # Prepare waveform generation parameters
    wf_params = {
        'approximant': approximant,
        'mass1': mass1, 'mass2': mass2,
        'spin1z': spin1z, 'spin2z': spin2z, 
        'inclination': 0.0, 'distance': distance,
        'delta_t': delta_t, 'f_lower': f_cutoff
    }
    
    # Add optional duration parameter
    if duration is not None:
        wf_params['duration'] = duration
    
    hp, hc = get_td_waveform(**wf_params)
    
    waveform_epoch = hp.start_time # Extract epoch from waveform. 
    
    data = np.loadtxt(sensitivity_file) # Load sensitivity curve
    frequencies = data[:, 0] # frequency grid 
    asd_values = data[:, 1] # ASD values 
    psd_values = asd_values**2  # Calculate PSDs from ASDs (Current file is in ASD)

    #Calculate the frequency resolution of the waveform 
    hp_freq = hp.to_frequencyseries() 
    
    # Use custom delta_f if provided, otherwise use waveform's natural delta_f
    if delta_f is not None:
        waveform_delta_f = delta_f
    else:
        waveform_delta_f = hp_freq.delta_f
    
    freqs = np.arange(0, sampling_rate/2 + waveform_delta_f, waveform_delta_f)  # Create frequency grid
    
    # Interpolation of PSD in log-log space
    log_freq = np.log10(frequencies) 
    log_psd = np.log10(psd_values)
    psd_interp = interp1d(
        log_freq, log_psd, bounds_error=False,
        fill_value=(log_psd[0], log_psd[-1]),
        kind='linear'
    )
    
    # Interpolate within valid frequency values  f_min < f < f_max
    uniform_psd = np.zeros(len(freqs)) # Create uniform PSD array
    valid_indices = (freqs > 0) & (freqs >= np.min(frequencies)) & (freqs <= np.max(frequencies)) # Boolean mask for frequencies
    uniform_psd[valid_indices] = 10**psd_interp(np.log10(freqs[valid_indices]))
    uniform_psd[freqs <= 0] = 0 # Handle edge cases
    uniform_psd[0] = uniform_psd[1]  # Fix zero frequency
    
    # Ensure no zeros in PSD
    mask = psd_values > 0
    if np.any(mask):
        min_psd_value = np.min(psd_values[mask])
        uniform_psd = np.maximum(uniform_psd, min_psd_value * 1e-6)
    
    # Create PSD object with matching delta_f as waveform.
    psd = FrequencySeries(uniform_psd, delta_f=waveform_delta_f)
    
    # Calculate SNR 
    try:
        # sigma calculation
        snr = sigma(hp, psd=psd, low_frequency_cutoff=f_cutoff)                
    except ValueError as e:
        print(f"Error in sigma calculation: {e}")
        # Alternative SNR calculation using matched filter
        matched_snr = matched_filter(hp, hp, psd=psd, low_frequency_cutoff=f_cutoff)
        snr = abs(matched_snr).max()
           
    # Scale to target SNR
    scale_factor = target_snr/snr
    scaled_hp = hp*scale_factor
    scaled_distance = distance/scale_factor
        
    # Generate noise
    try:
        psd_array = psd.numpy() # Check PSD for invalid values
        
        min_psd_value = 1e-30  
        if np.any(psd_array <= 0) or np.any(~np.isfinite(psd_array)):
            psd_array = np.maximum(psd_array, min_psd_value)
            psd_array = np.nan_to_num(psd_array, nan=min_psd_value, posinf=1e20, neginf=min_psd_value)
            psd = FrequencySeries(psd_array, delta_f=psd.delta_f)
        
        if use_buggy_noise:
            noise = noise_from_psd(len(hp), delta_t, psd, seed=random_seed)
        else:
            noise = noise_from_psd_exact_length(len(hp), delta_t, psd, seed=random_seed)
        
    except Exception as e:
        if use_buggy_noise:
            # Original GraviBERT's ET path silently falls back to Gaussian noise
            # when PyCBC/LAL PSD noise generation fails. The original fallback
            # uses the process-global NumPy RNG, so two separate runs are not
            # bitwise reproducible. Keep the same Gaussian fallback behavior,
            # but seed it from the per-waveform seed so sequential and parallel
            # integrated generation are deterministic.
            rng = np.random.RandomState(int(random_seed) % (2**32))
            noise_data = rng.normal(0, 0.02*np.mean(abs(hp)), len(hp))
            noise = TimeSeries(noise_data, delta_t=delta_t, epoch=hp.start_time)
        else:
            raise RuntimeError(
                f"ET PSD noise generation failed for length={len(hp)}, "
                f"delta_t={delta_t}, delta_f={psd.delta_f}, seed={random_seed}"
            ) from e
        
    noise._epoch = waveform_epoch
    
    # Apply frequency cutoff in time domain if needed 
    if f_cutoff > 0:
        from pycbc.filter import highpass
        noise = highpass(noise, f_cutoff)
    
    # Calculate strains for waveform and noise 
    noise_array = noise.numpy()
    signal_array = scaled_hp.numpy()
    noise_amp = np.max(np.abs(noise_array))
    noisy_signal = scaled_hp + noise # Combine signal and noise
    times = np.arange(0, len(hp))*delta_t # Time grid 

    # Useful diagnostics for debugging 
    if verbose:
        waveform_duration = len(hp) * delta_t
        print(f"-- Generated waveform: {len(hp)} samples, duration={waveform_duration:.2f}s")
        if duration is not None:
            print(f"-- Requested duration: {duration:.2f}s")
        print(f"-- Waveform delta_f: {waveform_delta_f:.6f} Hz")
        if delta_f is not None:
            print(f"-- Custom delta_f used: {delta_f:.6f} Hz")
            print(f"-- Natural waveform delta_f: {hp_freq.delta_f:.6f} Hz")
        print(f"-- PSD delta_f: {psd.delta_f:.6f} Hz")
        print(f"-- Delta_f match: {psd.delta_f == waveform_delta_f}")
        print(f"-- Original SNR: {snr:.2f}")
        print(f"-- Target SNR: {target_snr:.2f}")
        print(f"-- New distance: {scaled_distance:.6f} Mpc")
        
    # Plot results
    if plot:
        noisy_array = noisy_signal.numpy()        
        os.makedirs('et_output', exist_ok=True)
        # Plot waveforms
        plt.figure(figsize=(12, 10))

        plt.subplot(3, 1, 1)
        plt.plot(times, signal_array)
        plt.title(f'Clean Signal (m1={mass1}M☉, m2={mass2}M☉, d={distance}Mpc)')
        plt.ylabel('Strain')
        plt.grid(True)
        
        plt.subplot(3, 1, 2)
        plt.plot(times, noise_array)
        plt.title(f'ET Noise (max={noise_amp:.2e})')
        plt.ylabel('Strain')
        plt.grid(True)
        
        plt.subplot(3, 1, 3)
        plt.plot(times, noisy_array)
        plt.title(f'Noisy Signal (SNR={target_snr:.1f})')
        plt.xlabel('Time (s)')
        plt.ylabel('Strain')
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('et_output/et_waveform_full.png', dpi=150)
        plt.show()
        
        # Plot zoomed noise segment
        plt.figure(figsize=(12, 6))
        segment_length = 0.1  # 100ms
        start_idx = len(times) // 4
        end_idx = start_idx + int(segment_length / delta_t)
        plt.plot(times[start_idx:end_idx], noise_array[start_idx:end_idx])
        plt.title(f'ET Noise (Zoomed {segment_length*1000:.0f}ms segment)')
        plt.xlabel('Time (s)')
        plt.ylabel('Strain')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('et_output/et_noise_detail.png', dpi=150)
        plt.show()
        
        # Plot noise spectrum
        plt.figure(figsize=(10, 6))
        f, Pxx = signal.welch(noise_array, fs=sampling_rate, nperseg=min(len(noise_array)//4, 1024),
                             scaling='spectrum')
        plt.loglog(f, np.sqrt(Pxx), label='Noise ASD')
        plt.loglog(frequencies, asd_values, 'r--', alpha=0.7, label='Target ASD')
        plt.title('Noise Spectrum')
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('ASD (1/√Hz)')
        plt.legend()
        plt.grid(True, which='both')
        plt.tight_layout()
        plt.savefig('et_output/et_noise_spectrum.png', dpi=150)
        plt.show()
    
        
    return {
        'clean_signal': scaled_hp,
        'noise_signal': noise,
        'noisy_signal': noisy_signal,
        'times': times,
        'scaled_distance': scaled_distance,
        'snr': target_snr,
        'epoch': waveform_epoch }


def generate_ligo_waveform(
        mass1=36.0,          # BH mass in solar masses
        mass2=29.0,          # BH mass in solar masses
        spin1z = 0.4,       # BH spin in dimensionless units
        spin2z = -0.2,      # BH spin in dimensionless units
        distance=410.0,      # Distance in Mpc, initial guess
        target_snr=15.0,     # Target SNR
        f_lower=20.0,        # Lower frequency cutoff (Hz)
        sampling_rate=4096,  # Sampling rate (Hz)
        approximant="SEOBNRv4", # Waveform approximant
        detector="H1",       # LIGO detector: H1 or L1
        ra=0.0,              # Right ascension
        dec=0.0,             # Declination
        polarization=0.0,    # Polarization angle
        random_seed=42,
        generation_timeout=60,      # Increased timeout for IMRPhenomD 
        plot=False,           # Generate plots if True
        use_buggy_noise=False
    ):
    
    """
    Generates a single GW signal embedded in LIGO noise.

    This function simulates a gravitational waveform from a binary black hole merger,
    projects it onto a specified LIGO detector, scales it to a target SNR,
    and injects it into colored Gaussian noise generated from the standard
    'aLIGOZeroDetHighPower' Power Spectral Density (PSD).
    """
    
    delta_t = 1.0/sampling_rate

    sig.alarm(generation_timeout)
    
    try:
        hp, hc = get_td_waveform(
            approximant=approximant,
            mass1=mass1, mass2=mass2,
            spin1z=spin1z, spin2z=spin2z,
            distance=distance,
            delta_t=delta_t, f_lower=f_lower
        )
        sig.alarm(0)  # Disable the alarm if successful
    except TimeoutException:
        tqdm.write(f"TIMEOUT: Waveform generation for {mass1, mass2, spin1z, spin2z} exceeded {generation_timeout}s. Skipping.")
        return None
    except Exception as e:
        sig.alarm(0) # Disable the alarm on other errors too
        tqdm.write(f"ERROR: Waveform generation failed for {mass1, mass2, spin1z, spin2z}. Error: {e}")
        return None
    
    det = Detector(detector)   # Project onto detector
    signal = det.project_wave(hp, hc, ra, dec, polarization)
    waveform_epoch = signal._epoch # Get waveform epoch. Needed for synchronisation with noise. 
    psd_key = f"{detector}_{sampling_rate}_{len(signal)}"  # Get/append PSD from/to cache

    if psd_key in _PSD_CACHE: # Check if interpolation exists 
        psd = _PSD_CACHE[psd_key]
    else:
        df = 1.0 / (len(signal)*delta_t)  # Use PyCBC's built-in LIGO PSD
        psd = aLIGOZeroDetHighPower(len(signal)//2+1, df, f_lower)
        _PSD_CACHE[psd_key] = psd # Append it to the cache for future use
    
    
    snr = sigma(signal, psd=psd, low_frequency_cutoff=f_lower) # Calculate current SNR and scale signal in order to meet desired SNR 
    scaled_signal = signal * (target_snr/snr)
    if use_buggy_noise:
        noise = noise_from_psd(len(signal), delta_t, psd, seed=random_seed) # Original GraviBERT behavior.
    else:
        noise = noise_from_psd_exact_length(len(signal), delta_t, psd, seed=random_seed) # Fixed exact-length behavior.
    noise._epoch = waveform_epoch  # Set the same epoch as the waveform
    noisy_signal = scaled_signal + noise # Combine signal and noise

    scale_factor =  target_snr / snr
    scaled_distance = distance / scale_factor
    
    # Convert to numpy arrays - I adjust time to start at 0 for plotting, but this is a convention 
    start_time = float(waveform_epoch)
    times = np.arange(len(signal)) * delta_t + start_time
    signal_array = scaled_signal.numpy()
    noise_array = noise.numpy()
    noisy_array = noisy_signal.numpy()
    
    # Plot 
    if plot:
        plt.figure(figsize=(10, 6))
        plt.subplot(3, 1, 1)
        plt.plot(times, signal_array)
        plt.title(f'LIGO {detector} Signal (m1={mass1}M☉, m2={mass2}M☉)')
        plt.ylabel('Strain')
        plt.grid(True)
        
        plt.subplot(3, 1, 2)
        plt.plot(times, noise_array)
        plt.title('Detector Noise')
        plt.ylabel('Strain')
        plt.grid(True)
        
        plt.subplot(3, 1, 3)
        plt.plot(times, noisy_array)
        plt.title(f'Noisy Signal (SNR={target_snr:.1f})')
        plt.xlabel('Time (s)')
        plt.ylabel('Strain')
        plt.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    return {
        'clean_signal': scaled_signal,
        'noise_signal': noise,
        'noisy_signal': noisy_signal,
        'times': times,
        'snr': target_snr,
        'scaled_distance': scaled_distance,
        'detector': detector,
        'epoch': waveform_epoch
    }


def _save_batch(batch_results, metadata_file, h5_file, offset):
    """Save a batch of waveforms to disk."""
    if len(batch_results['mass1']) == 0:
        return
    
    # Append metadata to CSV
    metadata_dict = {
        'mass1': batch_results['mass1'], 'mass2': batch_results['mass2'], 
        'mtotal': batch_results['mtotal'], 'q': batch_results['q'],
        'spin1z': batch_results['spin1z'], 'spin2z': batch_results['spin2z'], 
        'chi_eff': batch_results['chi_eff'],
        'final_distance_for_snr': batch_results['final_distance_for_snr'],
        'target_snr': batch_results['target_snr'],
    }
    batch_df = pd.DataFrame(metadata_dict)
    batch_df.index += offset  # Adjust index for continuity
    batch_df.to_csv(metadata_file, mode='a', header=False, index_label='waveform_id')
    
    # Append waveforms to HDF5
    with h5py.File(h5_file, 'a') as f:
        for i in range(len(batch_results['mass1'])):
            waveform_idx = offset + i
            grp_name = f"waveform_{waveform_idx:06d}"
            grp = f.create_group(grp_name)
            
            grp.create_dataset('times', data=batch_results['times'][i])
            grp.create_dataset('clean_signal_hp', data=batch_results['clean_signal'][i])
            grp.create_dataset('noise_signal', data=batch_results['noise_signal'][i])
            grp.create_dataset('noisy_signal_hp', data=batch_results['noisy_signal'][i])
            
            grp.attrs['mass1'] = batch_results['mass1'][i]
            grp.attrs['mass2'] = batch_results['mass2'][i]
            grp.attrs['mtotal'] = batch_results['mtotal'][i]
            grp.attrs['q'] = batch_results['q'][i]
            grp.attrs['spin1z'] = batch_results['spin1z'][i]
            grp.attrs['spin2z'] = batch_results['spin2z'][i]
            grp.attrs['chi_eff'] = batch_results['chi_eff'][i]
            grp.attrs['final_distance_for_snr'] = batch_results['final_distance_for_snr'][i]
            grp.attrs['target_snr'] = batch_results['target_snr'][i]

def _empty_batch_results():
    """Create the same in-memory batch structure used by the sequential generator."""
    return {
        'mass1': [], 'mass2': [], 'mtotal': [], 'q': [], 'spin1z': [], 'spin2z': [], 'chi_eff': [],
        'final_distance_for_snr': [],
        'target_snr': [], 'clean_signal': [], 'noise_signal': [], 'noisy_signal': [],
        'times': [],
    }


def _initialize_metadata_file(metadata_file):
    """Create a metadata CSV with the original sequential column layout."""
    metadata_df = pd.DataFrame(columns=['mass1', 'mass2', 'mtotal', 'q', 'spin1z', 'spin2z',
                                       'chi_eff', 'final_distance_for_snr', 'target_snr'])
    metadata_df.to_csv(metadata_file, index_label='waveform_id')


def _enumerate_generation_tasks(m1_range, m2_range, spin_range, random_seed_base):
    """
    Enumerate generation tasks in exactly the same nested-loop order as
    generate_target_snr_dataset().

    The original sequential code increments current_seed once per completed
    loop iteration, including caught exceptions. Therefore, when waveform
    generators do not return None, the deterministic seed for task_id is
    random_seed_base + task_id.

    Returned-None skips are special: the original code's "continue" skips the
    seed increment. The parallel generator detects that case and aborts by
    default instead of silently producing a seed-shifted dataset.
    """
    tasks = []
    task_id = 0
    for m1_val in m1_range:
        for m2_val in m2_range:
            if m1_val >= m2_val:
                m1 = m1_val
                m2 = m2_val
                mtotal = m1 + m2
                q = m1 / m2 if m2 > 0 else 0

                for s1z in spin_range:
                    for s2z in spin_range:
                        chi_eff = (m1 * s1z + m2 * s2z) / mtotal if mtotal > 0 else 0
                        tasks.append({
                            'task_id': task_id,
                            'seed': random_seed_base + task_id,
                            'mass1': m1,
                            'mass2': m2,
                            'mtotal': mtotal,
                            'q': q,
                            'spin1z': s1z,
                            'spin2z': s2z,
                            'chi_eff': chi_eff,
                        })
                        task_id += 1
    return tasks


def _append_task_result(batch_results, task, data):
    """Append one generated waveform to a batch using the original field layout."""
    batch_results['mass1'].append(task['mass1'])
    batch_results['mass2'].append(task['mass2'])
    batch_results['mtotal'].append(task['mtotal'])
    batch_results['q'].append(task['q'])
    batch_results['spin1z'].append(task['spin1z'])
    batch_results['spin2z'].append(task['spin2z'])
    batch_results['chi_eff'].append(task['chi_eff'])
    batch_results['final_distance_for_snr'].append(data['scaled_distance'])
    batch_results['target_snr'].append(data['snr'])
    batch_results['clean_signal'].append(data['clean_signal'])
    batch_results['noise_signal'].append(data['noise_signal'])
    batch_results['noisy_signal'].append(data['noisy_signal'])
    batch_results['times'].append(data['times'])


def _generate_waveform_for_task(task, params):
    """Generate exactly one waveform for a pre-enumerated task."""
    detector_type = params['detector_type']

    if detector_type.upper() == "LIGO":
        return generate_ligo_waveform(
            mass1=task['mass1'], mass2=task['mass2'],
            spin1z=task['spin1z'], spin2z=task['spin2z'],
            distance=params['initial_distance_guess'],
            target_snr=params['target_snr_value'],
            f_lower=params['f_cutoff'],
            sampling_rate=params['sampling_rate'],
            approximant=params['approximant'],
            random_seed=task['seed'],
            plot=False,
            use_buggy_noise=params['use_buggy_noise']
        )

    if detector_type.upper() == "ET":
        return generate_et_waveform(
            mass1=task['mass1'], mass2=task['mass2'],
            spin1z=task['spin1z'], spin2z=task['spin2z'],
            distance=params['initial_distance_guess'],
            target_snr=params['target_snr_value'],
            f_cutoff=params['f_cutoff'],
            sampling_rate=params['sampling_rate'],
            approximant=params['approximant'],
            sensitivity_file=params['sensitivity_file'],
            random_seed=task['seed'],
            plot=False,
            verbose=params['verbose_waveform'],
            use_buggy_noise=params['use_buggy_noise']
        )

    raise ValueError(f"Unknown detector type: {detector_type}. Use 'LIGO' or 'ET'.")


def _generate_shard(shard_id, tasks, params, shard_dir, batch_size):
    """
    Generate a contiguous task shard in one worker process.

    Each worker writes only its own HDF5/CSV files. This avoids unsafe concurrent
    writes to the same HDF5 file. The parent process later merges shard files in
    shard_id order, which reproduces the sequential success ordering.
    """
    os.makedirs(shard_dir, exist_ok=False)
    metadata_file = os.path.join(shard_dir, 'metadata.csv')
    h5_file = os.path.join(shard_dir, 'waveforms.h5')
    _initialize_metadata_file(metadata_file)

    batch_results = _empty_batch_results()
    total_saved = 0
    failed_count = 0
    skipped_count = 0

    for task in tasks:
        try:
            data = _generate_waveform_for_task(task, params)

            if data is None:
                skipped_count += 1
                continue

            _append_task_result(batch_results, task, data)

            if len(batch_results['mass1']) >= batch_size:
                _save_batch(batch_results, metadata_file, h5_file, total_saved)
                total_saved += len(batch_results['mass1'])
                for key in batch_results:
                    batch_results[key].clear()

        except ValueError as ve:
            failed_count += 1
            print(
                f"Error: m1={task['mass1']}, m2={task['mass2']}, "
                f"s1z={task['spin1z']}, s2z={task['spin2z']}, "
                f"targetSNR={params['target_snr_value']}, seed={task['seed']}. Error: {ve}",
                flush=True
            )
        except Exception as e:
            failed_count += 1
            print(
                f"Unexpected Error: m1={task['mass1']}, m2={task['mass2']}, "
                f"s1z={task['spin1z']}, s2z={task['spin2z']}, "
                f"targetSNR={params['target_snr_value']}, seed={task['seed']}. Error: {e}",
                flush=True
            )

    if len(batch_results['mass1']) > 0:
        _save_batch(batch_results, metadata_file, h5_file, total_saved)
        total_saved += len(batch_results['mass1'])

    return {
        'shard_id': shard_id,
        'attempted': len(tasks),
        'saved': total_saved,
        'failed': failed_count,
        'skipped': skipped_count,
        'metadata_file': metadata_file,
        'h5_file': h5_file,
        'shard_dir': shard_dir,
    }


def _prepare_parallel_output(output_dir, overwrite_output):
    """Create/check output paths for parallel generation."""
    os.makedirs(output_dir, exist_ok=True)
    metadata_file = os.path.join(output_dir, 'metadata.csv')
    h5_file = os.path.join(output_dir, 'waveforms.h5')
    shards_dir = os.path.join(output_dir, '_parallel_shards')

    existing_paths = [path for path in (metadata_file, h5_file, shards_dir) if os.path.exists(path)]
    if existing_paths:
        if not overwrite_output:
            existing = "\n  ".join(existing_paths)
            raise FileExistsError(
                "Parallel generation refuses to overwrite existing output files. "
                "Use --overwrite if these are disposable generated outputs.\n"
                f"Existing paths:\n  {existing}"
            )

        for path in existing_paths:
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.remove(path)

    os.makedirs(shards_dir, exist_ok=False)
    return metadata_file, h5_file, shards_dir


def _merge_parallel_shards(shard_results, metadata_file, h5_file):
    """
    Merge per-shard outputs into the original final dataset format.

    Shards are merged by shard_id, and groups inside each shard are merged by
    their zero-padded local waveform name. Final waveform ids are re-packed as
    waveform_000000, waveform_000001, ... exactly like the sequential generator.
    """
    ordered_shards = sorted(shard_results, key=lambda item: item['shard_id'])

    metadata_header = "waveform_id,mass1,mass2,mtotal,q,spin1z,spin2z,chi_eff,final_distance_for_snr,target_snr\n"
    metadata_idx = 0
    with open(metadata_file, 'w') as output_metadata:
        output_metadata.write(metadata_header)
        for result in ordered_shards:
            if not os.path.exists(result['metadata_file']):
                continue
            with open(result['metadata_file'], 'r') as shard_metadata:
                next(shard_metadata, None)  # Skip shard header.
                for line in shard_metadata:
                    if not line.strip():
                        continue
                    _, row_without_local_id = line.split(',', 1)
                    output_metadata.write(f"{metadata_idx},{row_without_local_id}")
                    metadata_idx += 1

    output_idx = 0
    with h5py.File(h5_file, 'w') as output_h5:
        for result in ordered_shards:
            if not os.path.exists(result['h5_file']):
                continue
            with h5py.File(result['h5_file'], 'r') as shard_h5:
                for source_name in sorted(shard_h5.keys()):
                    target_name = f"waveform_{output_idx:06d}"
                    output_h5.copy(shard_h5[source_name], target_name)
                    output_idx += 1

    if metadata_idx != output_idx:
        raise RuntimeError(
            f"Merged metadata/HDF5 count mismatch: metadata rows={metadata_idx}, HDF5 groups={output_idx}"
        )

    return {'total_saved': output_idx}


def generate_target_snr_dataset_parallel(
        m1_range,
        m2_range,
        spin_range,
        target_snr_value=50.0,
        initial_distance_guess=1000.0,
        f_cutoff=20.0,
        sampling_rate=4096,
        sensitivity_file="ETB_PSD.txt",
        approximant="SEOBNRv4",
        random_seed_base=42,
        output_dir='et_target_snr_dataset',
        verbose_waveform=False,
        detector_type="LIGO",
        batch_size=1000,
        num_workers=4,
        shard_size=250,
        keep_shards=False,
        overwrite_output=False,
        allow_skips=False,
        use_buggy_noise=False
    ):
    """
    Parallel version of generate_target_snr_dataset().

    Determinism guarantee:
    - tasks are pre-enumerated in the exact sequential nested-loop order;
    - seed = random_seed_base + task_id;
    - each shard is contiguous in task order;
    - final merge is by shard_id, then local waveform order.

    This preserves the same final ordering as the sequential generator, including
    packed waveform ids when a task raises an exception.

    Important compatibility note:
    the original sequential loop uses "continue" when a waveform generator returns
    None, which skips the current_seed increment. That makes later noise seeds
    depend on earlier runtime failures. For safety, this parallel implementation
    aborts on returned-None skips by default instead of silently producing a
    seed-shifted dataset. Pass allow_skips=True only if you accept that behavior.
    """
    start_time = time.time()

    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")
    if shard_size < 1:
        raise ValueError("shard_size must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    tasks = _enumerate_generation_tasks(m1_range, m2_range, spin_range, random_seed_base)
    unique_combinations = len(tasks)

    print(f"Detector Type: {detector_type}")
    print(f"Target SNR: {target_snr_value}")
    print(f"Approximant: {approximant}")
    print(f"Folder: {output_dir}")
    print(f"Total unique parameter combinations: {unique_combinations}")
    print(f"Parallel workers: {num_workers}")
    print(f"Shard size: {shard_size}")
    print(f"Allow skips: {allow_skips}")
    print(f"Buggy noise compatibility mode: {use_buggy_noise}")

    metadata_file, h5_file, shards_dir = _prepare_parallel_output(output_dir, overwrite_output)

    params = {
        'target_snr_value': target_snr_value,
        'initial_distance_guess': initial_distance_guess,
        'f_cutoff': f_cutoff,
        'sampling_rate': sampling_rate,
        'sensitivity_file': sensitivity_file,
        'approximant': approximant,
        'verbose_waveform': verbose_waveform,
        'detector_type': detector_type,
        'use_buggy_noise': use_buggy_noise,
    }

    shard_specs = []
    for shard_id, start_idx in enumerate(range(0, unique_combinations, shard_size)):
        shard_tasks = tasks[start_idx:start_idx + shard_size]
        shard_dir = os.path.join(shards_dir, f"shard_{shard_id:06d}")
        shard_specs.append((shard_id, shard_tasks, params, shard_dir, batch_size))

    shard_results = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(_generate_shard, shard_id, shard_tasks, params, shard_dir, batch_size): shard_id
            for shard_id, shard_tasks, params, shard_dir, batch_size in shard_specs
        }

        progress_bar = tqdm(total=unique_combinations, desc=f"Generating dataset in parallel (Target SNR={target_snr_value})")
        for future in as_completed(futures):
            result = future.result()
            shard_results.append(result)
            progress_bar.update(result['attempted'])
            tqdm.write(
                f"Finished shard {result['shard_id']:06d}: "
                f"attempted={result['attempted']}, saved={result['saved']}, "
                f"skipped={result['skipped']}, failed={result['failed']}"
            )
        progress_bar.close()

    total_generated = sum(result['saved'] for result in shard_results)
    total_failed = sum(result['failed'] for result in shard_results)
    total_skipped = sum(result['skipped'] for result in shard_results)

    if total_skipped > 0 and not allow_skips:
        raise RuntimeError(
            "Parallel generation encountered waveform-generation skips "
            f"(returned None) in {total_skipped} attempted samples. "
            "The original sequential code accidentally does not increment the "
            "noise seed after these skips, so exact sequential equivalence is "
            "not guaranteed. Re-run with different parameters/timeouts, inspect "
            "the shard logs, or pass --allow-skips if you accept this divergence."
        )

    merge_result = _merge_parallel_shards(shard_results, metadata_file, h5_file)
    total_saved = merge_result['total_saved']

    print(f"Generated {total_generated} out of {unique_combinations} unique combinations.")
    print(f"Skipped {total_skipped}; failed {total_failed}.")
    print(f"Merged {total_saved} waveforms into final dataset.")

    if not keep_shards:
        shutil.rmtree(shards_dir)
    else:
        print(f"Kept shard files in: {shards_dir}")

    end_time = time.time()
    elapsed_time = end_time - start_time
    hours, remainder = divmod(elapsed_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"Elapsed time: {int(hours):02d}:{int(minutes):02d}:{seconds:.2f}")

    return {
        "total_generated": total_generated,
        "total_saved": total_saved,
        "total_failed": total_failed,
        "total_skipped": total_skipped,
    }

def generate_target_snr_dataset(
        m1_range,
        m2_range,
        spin_range,
        target_snr_value=50.0,
        initial_distance_guess=1000.0,
        f_cutoff=20.0,
        sampling_rate=4096,
        sensitivity_file="ETB_PSD.txt",
        approximant="SEOBNRv4",
        random_seed_base=42,
        output_dir='et_target_snr_dataset',
        verbose_waveform=False,
        detector_type="LIGO",
        batch_size=1000,
        use_buggy_noise=False
    ):
    """
    Generates and saves a dataset of gravitational waveforms over a parameter grid.

    This function iterates through all unique combinations of masses and spins from
    the provided ranges, generates a corresponding waveform using either LIGO or ET
    waveform generator based on detector_type parameter.

    Parameters
    ----------
    m1_range : list[float]
        A list or array of primary mass values to sample from.
    m2_range : list[float]
        A list or array of secondary mass values to sample from.
    spin_range : list[float]
        A list or array of spin values to sample from for both s1z and s2z.
    target_snr_value : float
        The target SNR for all waveforms in the dataset.
    initial_distance_guess : float
        Initial distance guess in Mpc (will be scaled to achieve target SNR).
    f_cutoff : float
        Lower frequency cutoff in Hz.
    sampling_rate : int
        Sampling rate in Hz.
    sensitivity_file : str
        Path to sensitivity file (used for ET detector).
    approximant : str
        Waveform approximant to use (e.g., "SEOBNRv4", "IMRPhenomD").
    random_seed_base : int
        Base random seed for reproducible generation.
    output_dir : str
        The directory where the output `metadata.csv` and `waveforms.h5` will be saved.
    verbose_waveform : bool
        Whether to print verbose waveform generation information.
    detector_type : str
        Detector type: "LIGO" or "ET". Determines which waveform generator to use.
    batch_size : int
        Number of waveforms to process before saving to disk (default 1000).
        Helps prevent memory overflow for large datasets.
    """
    start_time = time.time()
    
    # Calculate unique combinations to adjust progress bar
    unique_combinations = 0
    for m1_val in m1_range:
        for m2_val in m2_range:
            if m1_val >= m2_val:
                unique_combinations += len(spin_range) * len(spin_range)
    
    # Print out information
    print(f"Detector Type: {detector_type}")
    print(f"Target SNR: {target_snr_value}")
    print(f"Approximant: {approximant}")
    print(f"Folder: {output_dir}")
    print(f"Total unique parameter combinations: {unique_combinations}")
    print(f"Buggy noise compatibility mode: {use_buggy_noise}")
    
    # Initialize batch processing
    os.makedirs(output_dir, exist_ok=True)
    batch_results = {
        'mass1': [], 'mass2': [], 'mtotal': [], 'q': [], 'spin1z': [], 'spin2z': [], 'chi_eff': [],
        'final_distance_for_snr': [], 
        'target_snr': [], 'clean_signal': [], 'noise_signal': [], 'noisy_signal': [],
        'times': [],
    }
    
    # Initialize files for incremental saving
    metadata_file = os.path.join(output_dir, 'metadata.csv')
    h5_file = os.path.join(output_dir, 'waveforms.h5')
    
    # Create metadata CSV with headers
    metadata_df = pd.DataFrame(columns=['mass1', 'mass2', 'mtotal', 'q', 'spin1z', 'spin2z', 
                                       'chi_eff', 'final_distance_for_snr', 'target_snr'])
    metadata_df.to_csv(metadata_file, index_label='waveform_id')
    
    progress_bar = tqdm(total=unique_combinations, desc=f"Generating dataset (Target SNR={target_snr_value})")
    current_seed = random_seed_base
    wave_counter = 0
    total_saved = 0

    for m1_val in m1_range:
        for m2_val in m2_range:
            # Only consider combinations where m1 ≥ m2 to avoid duplicates
            if m1_val >= m2_val:
                m1 = m1_val  
                m2 = m2_val  
                mtotal = m1 + m2
                q = m1 / m2 if m2 > 0 else 0
                
                for s1z in spin_range:
                    for s2z in spin_range:
                        chi_eff = (m1 * s1z + m2 * s2z) / mtotal if mtotal > 0 else 0
                        try:
                            # Choose waveform generator based on detector type
                            if detector_type.upper() == "LIGO":
                                data = generate_ligo_waveform(
                                    mass1=m1, mass2=m2, spin1z=s1z, spin2z=s2z,
                                    distance=initial_distance_guess, target_snr=target_snr_value,
                                    f_lower=f_cutoff, sampling_rate=sampling_rate, approximant=approximant,
                                    random_seed=current_seed,
                                    plot=False,
                                    use_buggy_noise=use_buggy_noise
                                )
                            elif detector_type.upper() == "ET":
                                data = generate_et_waveform(
                                    mass1=m1, mass2=m2, spin1z=s1z, spin2z=s2z,
                                    distance=initial_distance_guess, target_snr=target_snr_value,
                                    f_cutoff=f_cutoff, sampling_rate=sampling_rate, approximant=approximant,
                                    sensitivity_file=sensitivity_file,
                                    random_seed=current_seed,
                                    plot=False,
                                    verbose=verbose_waveform,
                                    use_buggy_noise=use_buggy_noise
                                )
                            else:
                                raise ValueError(f"Unknown detector type: {detector_type}. Use 'LIGO' or 'ET'.")

                            if data is None:
                              continue
                            
                            # Store results as before
                            batch_results['mass1'].append(m1)
                            batch_results['mass2'].append(m2)
                            batch_results['mtotal'].append(mtotal)
                            batch_results['q'].append(q)
                            batch_results['spin1z'].append(s1z)
                            batch_results['spin2z'].append(s2z)
                            batch_results['chi_eff'].append(chi_eff)
                            batch_results['final_distance_for_snr'].append(data['scaled_distance'])
                            batch_results['target_snr'].append(data['snr'])
                            batch_results['clean_signal'].append(data['clean_signal'])
                            batch_results['noise_signal'].append(data['noise_signal'])
                            batch_results['noisy_signal'].append(data['noisy_signal'])
                            batch_results['times'].append(data['times'])
                            
                            wave_counter += 1
                            
                            # Save batch when it reaches batch_size
                            if len(batch_results['mass1']) >= batch_size:
                                _save_batch(batch_results, metadata_file, h5_file, total_saved)
                                total_saved += len(batch_results['mass1'])
                                # Clear batch
                                for key in batch_results:
                                    batch_results[key].clear()
                                tqdm.write(f"Saved batch of {batch_size} waveforms. Total saved: {total_saved}")
                        except ValueError as ve:
                            tqdm.write(f"Error: m1={m1}, m2={m2}, s1z={s1z}, s2z={s2z}, targetSNR={target_snr_value}, seed={current_seed}. Error: {ve}")
                        except Exception as e: 
                            tqdm.write(f"Unexpected Error: m1={m1}, m2={m2}, s1z={s1z}, s2z={s2z}, targetSNR={target_snr_value}, seed={current_seed}. Error: {e}")
                        
                        current_seed += 1
                        progress_bar.update(1)
    
    progress_bar.close()
    print(f"Generated {wave_counter} out of {unique_combinations} unique combinations.")
    
    # Save any remaining waveforms in the final batch
    if len(batch_results['mass1']) > 0:
        _save_batch(batch_results, metadata_file, h5_file, total_saved)
        total_saved += len(batch_results['mass1'])
        print(f"Saved final batch of {len(batch_results['mass1'])} waveforms. Total saved: {total_saved}")
    
    # Add elapsed time display
    end_time = time.time()
    elapsed_time = end_time - start_time
    hours, remainder = divmod(elapsed_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"Elapsed time: {int(hours):02d}:{int(minutes):02d}:{seconds:.2f}")
    
    return {"total_generated": wave_counter, "total_saved": total_saved}

    

def save_et_target_snr_results(results, output_dir):

    os.makedirs(output_dir, exist_ok=True)
    
    metadata_dict_for_csv = {
        'mass1': results['mass1'], 'mass2': results['mass2'], 
        'mtotal': results['mtotal'], 'q': results['q'],
        'spin1z': results['spin1z'], 'spin2z': results['spin2z'], 
        'chi_eff': results['chi_eff'],
        'final_distance_for_snr': results['final_distance_for_snr'],
        'target_snr': results['target_snr'],
    }
    df = pd.DataFrame(metadata_dict_for_csv)
    df.to_csv(os.path.join(output_dir, 'metadata.csv'), index_label='waveform_id')

    with h5py.File(os.path.join(output_dir, 'waveforms.h5'), 'w') as f:
        for i in range(len(results['mass1'])):
            grp_name = f"waveform_{i:06d}" 
            grp = f.create_group(grp_name)
            
            grp.create_dataset('times', data=results['times'][i])
            grp.create_dataset('clean_signal_hp', data=results['clean_signal'][i])
            grp.create_dataset('noise_signal', data=results['noise_signal'][i])
            grp.create_dataset('noisy_signal_hp', data=results['noisy_signal'][i])
            
            grp.attrs['mass1'] = results['mass1'][i]
            grp.attrs['mass2'] = results['mass2'][i]
            grp.attrs['mtotal'] = results['mtotal'][i]
            grp.attrs['q'] = results['q'][i]
            grp.attrs['spin1z'] = results['spin1z'][i]
            grp.attrs['spin2z'] = results['spin2z'][i]
            grp.attrs['chi_eff'] = results['chi_eff'][i]
            grp.attrs['final_distance_for_snr'] = results['final_distance_for_snr'][i]
            grp.attrs['target_snr'] = results['target_snr'][i]
