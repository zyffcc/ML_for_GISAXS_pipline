import bornagain as ba
from bornagain import deg, nm, R3
import numpy as np
from matplotlib import pyplot as plt
from scipy.ndimage import zoom
from scipy.stats import truncnorm
from tqdm import tqdm
import tensorflow as tf
import fabio
import cv2
import sys
import os
from datetime import datetime

sys.path.append('/home/zhaiyufe/PycharmProjects/ML_gisaxs/tools')
from Preprocessing import Preprocessing
from StructureFactor import StructureFactor
from Detector import Detector, Mask

def resize_matrix(matrix, new_shape):
    """
    Resize a matrix to a new shape using interpolation.

    Parameters:
    matrix (np.ndarray): The input matrix to be resized.
    new_shape (tuple): The desired shape of the output matrix.

    Returns:
    np.ndarray: The resized matrix.
    """
    # Calculate the zoom factors for each dimension
    zoom_factors = [n / float(o) for n, o in zip(new_shape, matrix.shape)]
    
    # Use scipy.ndimage.zoom to resize the matrix
    resized_matrix = zoom(matrix, zoom_factors, order=0)  # order=0 for nearest neighbor
    
    return resized_matrix

def serialize_example(input_data, output_data):
    feature = {
        'input': tf.train.Feature(float_list=tf.train.FloatList(value=input_data)),
        'output': tf.train.Feature(float_list=tf.train.FloatList(value=output_data))
    }
    example_proto = tf.train.Example(features=tf.train.Features(feature=feature))
    return example_proto.SerializeToString()

def write_tfrecord(input_data, output_data, filename):
    print(f"Writing {filename}")
    with tf.io.TFRecordWriter(filename) as writer:
        for inp, out in tqdm(zip(input_data, output_data), total=len(input_data), desc=f"Writing {filename}"):
            example = serialize_example(inp.flatten(), out.flatten())
            writer.write(example)
    print(f"Completed writing {filename}")

def get_materials():
    """Define material properties from cbfshow system"""
    materials = {}
    materials["Cu"] = (1.154e-05, 9.6949e-07)  # Cu particles
    materials["TiO2"] = (5.82e-06, 1.41e-07)   # TiO2 substrate
    return materials

def get_sample(R, h):
    """Create BornAgain sample with Cu spherical particles on TiO2 substrate"""
    # Define materials
    materials = get_materials()
    material_Particle = ba.RefractiveMaterial("Particle", materials["Cu"][0], materials["Cu"][1])
    material_Substrate = ba.RefractiveMaterial("Substrate", materials["TiO2"][0], materials["TiO2"][1])
    material_Vacuum = ba.RefractiveMaterial("Vacuum", 0.0, 0.0)

    # Define form factors - sphere (only R parameter)
    ff = ba.HemiEllipsoid(R*nm, R*nm, h*nm)  # R is radius

    # Define particles
    particle = ba.Particle(material_Particle, ff)

    # Define particle layouts
    layout = ba.ParticleLayout()
    layout.addParticle(particle, 1.0)
    layout.setTotalParticleSurfaceDensity(0.01)
    
    # Define roughness (optional)
    roughness = ba.LayerRoughness(3, 0.3, 5*nm)

    # Define layers
    layer_1 = ba.Layer(material_Vacuum)
    layer_1.addLayout(layout)
    layer_2 = ba.Layer(material_Substrate)

    # Define sample
    sample = ba.MultiLayer()
    sample.addLayer(layer_1)
    sample.addLayer(layer_2)
    # sample.addLayerWithTopRoughness(layer_2, roughness)

    return sample

def get_simulation(sample, incident_angle=0.4, wavelength=0.1025, crop_params=None, distance=4177.3, beam_center_x=777.829, beam_center_y=269.959):
    """Create GISAXS simulation with updated parameters from cbfshow"""
    if crop_params is None:
        crop_params = [300, 800, 440, 700]
    
    # Define GISAXS simulation
    beam = ba.Beam(100000000.0, wavelength * nm, incident_angle * deg)

    # Detector setup with cbfshow parameters
    detector = ba.RectangularDetector(
        256, (1475-crop_params[0]-crop_params[3]) * 0.172, 
        256, (1679 - crop_params[1] - crop_params[2]) * 0.172
    )  # 0.172 mm pixel size
    
    # Beam center from cbfshow - use 4177.3 mm distance
    detector.setPerpendicularToDirectBeam(
        distance,  # 4177.3 mm distance
        (beam_center_x - crop_params[0]) * 0.172,
        (beam_center_y - crop_params[2]) * 0.172
    )

    simulation = ba.ScatteringSimulation(beam, sample, detector)
    return simulation

def generate_gaussian_matrix(size=30, mu1_min=0, mu1_max=1, mu2_min=0, mu2_max=1, 
                             sigma1_min=0.01, sigma1_max=0.5, sigma2_min=0.01, sigma2_max=0.5, 
                             covariance_min=0, covariance_max=1):
    """Generate 2D Gaussian distribution for particle size distribution"""
    x = np.linspace(0, 1, size)
    y = np.linspace(0, 1, size)
    x, y = np.meshgrid(x, y)
    
    # Flatten the coordinates
    pos = np.empty(x.shape + (2,))
    pos[:, :, 0] = x
    pos[:, :, 1] = y
    
    # Randomly generated parameters
    mu1 = np.random.uniform(mu1_min, mu1_max)
    mu2 = np.random.uniform(mu2_min, mu2_max)
    sigma1 = np.random.uniform(sigma1_min, sigma1_max)
    sigma2 = np.random.uniform(sigma2_min, sigma2_max)
    covariance = np.random.uniform(covariance_min, covariance_max)
    
    # Covariance matrix
    cov_matrix = np.array([[sigma1**2, covariance * sigma1 * sigma2],
                           [covariance * sigma1 * sigma2, sigma2**2]])
    
    mu = np.array([mu1, mu2])
    
    # Generate 2D Gaussian distribution
    g = np.exp(-0.5 * np.einsum('...k,kl,...l->...', pos - mu, np.linalg.inv(cov_matrix), pos - mu))
    
    return g / g.sum()

def generate_data(hr_data_dict, num_sets, dist_gaussians=5, size=30, s1_min=0.01, s1_max=0.5, s2_min=0.01, s2_max=0.5):
    """Generate training data using Gaussian mixture models"""
    final_data_list = []
    gaussian_matrices_hR_list = []

    for n in tqdm(range(num_sets), desc="Generating data"):
        # Random weights for Gaussian mixture
        random_weights_hR = np.random.dirichlet(alpha=[1] * dist_gaussians, size=1)[0]

        # Generate weighted sum of Gaussian matrices
        gaussian_matrices_hR = sum(
            generate_gaussian_matrix(size, sigma1_min=s1_min, sigma1_max=s1_max, 
                                    sigma2_min=s2_min, sigma2_max=s2_max) * random_weights_hR[i] 
            for i in range(dist_gaussians)
        )

        # Normalize
        gaussian_matrices_hR /= gaussian_matrices_hR.sum()

        # Generate final data by weighted sum of pre-computed patterns
        final_data = np.zeros((256, 256))

        for i in range(size):
            for j in range(size):
                hr_data = hr_data_dict[(i, j)]
                final_data += hr_data * gaussian_matrices_hR[i, j]

        # Store results
        final_data_list.append(final_data)
        gaussian_matrices_hR_list.append(gaussian_matrices_hR)

    return np.array(final_data_list), np.array(gaussian_matrices_hR_list)

def main():
    # Updated parameters from cbfshow system (corrected to match exactly)
    crop_params = [300, 800, 440, 700]  # From cbfshow.ipynb
    incident_angle = 0.4  # degrees (corrected to 0.4)
    incident_angle_detector = 1.0  # degrees (for detector calculation)
    wavelength = 0.1025  # nm
    distance = 4177.3  # mm (corrected: use 4177.3 for both simulation and detector)
    beam_center_x = 777.829  # From cbfshow
    beam_center_y = 269.959  # From cbfshow
    snr_min = 30
    snr_max = 90
    R_max = 30  # Changed from 15 to 30
    size = 30  # Grid size for R and h
    dist_gaussians = 3

    print(f"Parameters set:")
    print(f"Crop params: {crop_params}")
    print(f"Incident angle (simulation): {incident_angle}°")
    print(f"Incident angle (detector): {incident_angle_detector}°")
    print(f"Wavelength: {wavelength} nm")
    print(f"Distance: {distance} mm")
    print(f"Beam center: ({beam_center_x}, {beam_center_y})")
    print(f"R range: 0.05-{R_max} nm")
    print(f"SNR range: {snr_min}-{snr_max}")

    # Load the pre-made mask file
    try:
        mask = np.load('mask.npy')
        print(f"Mask loaded successfully with shape: {mask.shape}")
        print(f"Mask contains {np.sum(mask)} masked pixels out of {mask.size} total pixels")
    except FileNotFoundError:
        print("Error: mask.npy not found in current directory")
        print("Please ensure the mask file is in the current working directory")
        mask = None

    # Set up detector parameters with cbfshow configuration
    detector_params = [
        256, (1475-crop_params[0]-crop_params[3]) * 0.172, 
        256, (1679 - crop_params[1] - crop_params[2]) * 0.172
    ]  # [Nx, width_x, Ny, width_y] in mm

    beam_center = [
        (beam_center_x - crop_params[0]) * 0.172,
        (beam_center_y - crop_params[2]) * 0.172
    ]  # Beam center in mm

    # Use same distance for detector calculation as cbfshow
    theta_in_deg = np.deg2rad(incident_angle_detector)  # Use 1.0° for detector calculation
    k0 = 2 * np.pi / wavelength  # Wavevector

    # Calculate q-vectors using the same distance (4177.3 mm)
    detector = Detector(detector_params, beam_center, distance, theta_in_deg, wavelength)
    qx, qy, qz, qr = detector.calculate_q_vectors()

    print(f"Detector parameters set:")
    print(f"Detector size: {detector_params[0]}x{detector_params[2]} pixels")
    print(f"Physical size: {detector_params[1]:.1f}x{detector_params[3]:.1f} mm")
    print(f"Distance: {distance} mm")
    print(f"Incident angle for simulation: {incident_angle}°")
    print(f"Incident angle for q-calculation: {incident_angle_detector}°")
    print(f"Q-range: qy [{qy.min():.3f}, {qy.max():.3f}], qz [{qz.min():.3f}, {qz.max():.3f}] nm⁻¹")

    # Build Particle Size Dictionary
    # Define the size range of particles (updated to 0-30 nm)
    R_bins = np.linspace(0.05, R_max, size + 1)
    h_bins = np.linspace(0.05, R_max, size + 1)
    hr_data_dict = {}

    print(f"Building particle size dictionary...")
    print(f"R range: {R_bins[0]:.2f} - {R_bins[-1]:.2f} nm")
    print(f"h range: {h_bins[0]:.2f} - {h_bins[-1]:.2f} nm")
    print(f"Total simulations: {size}x{size} = {size**2}")
    print("This may take several minutes...")

    # Generate GISAXS patterns for all R,h combinations
    for i in tqdm(range(size), desc="Simulating R values"):
        for j in range(size):
            R = (R_bins[i] + R_bins[i+1]) / 2
            h = (h_bins[j] + h_bins[j+1]) / 2
            
            sample = get_sample(R, h)
            simulation = get_simulation(sample, incident_angle, wavelength, crop_params, distance, beam_center_x, beam_center_y)
            result = simulation.simulate()
            hr_data_dict[(i, j)] = result.array() / R**4 / h**2

    print(f"\nCompleted building hr_data_dict with {len(hr_data_dict)} entries")
    print(f"Sample pattern shape: {hr_data_dict[(0,0)].shape}")

    # Generate training dataset
    num_samples = 100000  # Large number for production
    print(f"Generating {num_samples} training samples...")

    final_data, gaussian_matrices_hR = generate_data(
        hr_data_dict, num_samples, dist_gaussians, size, s1_max=0.3, s2_max=0.3
    )

    # Reshape data
    data = final_data.reshape(-1, 256, 256, 1).astype(np.float32)
    gaussian_matrices_hR = gaussian_matrices_hR.reshape(-1, 30, 30, 1).astype(np.float32)
    data_contain = np.zeros(data.shape[:3])

    print(f"Generated data shapes:")
    print(f"Raw patterns: {data.shape}")
    print(f"Size distributions: {gaussian_matrices_hR.shape}")

    # Apply Structure Factor and Preprocessing
    ff_params = []

    print("Applying structure factors and preprocessing...")
    print(f"Processing {data.shape[0]} samples...")

    for i in tqdm(range(data.shape[0]), desc="Processing samples"):
        # Calculate R constraint from size distribution
        horizontal_sum = np.sum(gaussian_matrices_hR[i].squeeze(), axis=1)
        R_constraint = np.argmax(horizontal_sum) * 2 / 2  # Scale to actual R value
        
        # Updated D range constraints (upper limit changed to 60)
        lower = max(R_constraint, 5)
        upper = 60  # Changed from 30 to 60
        
        # Updated sigma_distance formula (60 instead of 30)
        mu = R_constraint
        sigma_distance = (60 - R_constraint) / 4  # Changed from 30 to 60
        
        # Truncated normal distribution for D
        a, b = (lower - mu) / sigma_distance, (upper - mu) / sigma_distance
        D = truncnorm.rvs(a, b, loc=mu, scale=sigma_distance)
        
        # SNR range updated to 50-90
        snr = np.random.uniform(snr_min, snr_max)
        
        # Structure factor parameters
        sigma = np.random.uniform(0.05, 0.3) * D
        
        # Calculate structure factor
        sf = StructureFactor(D).paracrystal(qy, sigma)
        sf[np.isnan(sf)] = 1  # Replace NaN values
        
        # Debye-Waller factor
        Debye_Waller_factor = np.random.uniform(0, 0.3)
        ff_params.append([D, sigma, Debye_Waller_factor])
        
        DW_factor = np.exp(-Debye_Waller_factor**2 * qz**2)
        sf = sf * DW_factor
        
        # Apply structure factor to data
        data_preprocessed = data[i].squeeze() * sf
        
        # Add Gaussian noise with updated SNR range
        data_preprocessed = Preprocessing(data_preprocessed).add_gaussian_noise(snr, mode='avoid_negative')
        
        # Log and normalize
        data_preprocessed = Preprocessing(data_preprocessed).log_and_normalize()
        
        # Apply mask if available
        if mask is not None:
            data_preprocessed[mask] = -1
        
        # Crop pattern
        data_preprocessed = Preprocessing(data_preprocessed).crop_pattern()
        
        data_contain[i] = data_preprocessed

    # Convert ff_params to numpy array
    ff_params = np.array(ff_params).squeeze()

    print(f"\nPreprocessing completed!")
    print(f"Final data shape: {data_contain.shape}")
    print(f"Structure factor parameters shape: {ff_params.shape}")
    print(f"Size distributions shape: {gaussian_matrices_hR.shape}")

    print(f"\nStructure factor parameter statistics:")
    print(f"D range: {ff_params[:, 0].min():.2f} - {ff_params[:, 0].max():.2f} nm")
    print(f"Sigma range: {ff_params[:, 1].min():.2f} - {ff_params[:, 1].max():.2f}")
    print(f"DW factor range: {ff_params[:, 2].min():.2f} - {ff_params[:, 2].max():.2f}")

    # Save Dataset to TFRecord Format
    # Create output directory if it doesn't exist
    output_dir = '/data/dust/user/zhaiyufe/TrainSet/Cu_TiO2_Build'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    # Get suffix from command line argument
    suffix = sys.argv[1] if len(sys.argv) > 1 else "test"

    # Define file names with descriptive suffixes
    ff_filename = f'{output_dir}/Cu_TiO2_ff_Hemisphere_snr{snr_min}to{snr_max}_R0to{R_max}_{suffix}.tfrecord'
    sf_filename = f'{output_dir}/Cu_TiO2_sf_Hemisphere_snr{snr_min}to{snr_max}_R0to{R_max}_{suffix}.tfrecord'

    print(f"Saving datasets to:")
    print(f"Form factor dataset: {ff_filename}")
    print(f"Structure factor dataset: {sf_filename}")

    # Save form factor dataset (patterns -> size distributions)
    write_tfrecord(data_contain, gaussian_matrices_hR, ff_filename)

    # Save structure factor dataset (patterns -> SF parameters)
    write_tfrecord(data_contain, ff_params, sf_filename)

    print(f"\n=== Dataset Generation Summary ===")
    print(f"Material system: Cu particles on TiO2 substrate")
    print(f"Number of samples: {data_contain.shape[0]}")
    print(f"Pattern size: {data_contain.shape[1]}x{data_contain.shape[2]}")
    print(f"Size distribution grid: {gaussian_matrices_hR.shape[1]}x{gaussian_matrices_hR.shape[2]}")
    print(f"R range: 0.05-{R_max} nm")
    print(f"Incident angle: {incident_angle}°")
    print(f"Wavelength: {wavelength} nm")
    print(f"SNR range: {snr_min}-{snr_max}")
    print(f"Structure factor D range: 5-60 nm")
    print(f"Files saved to: {output_dir}")
    print(f"Suffix: {suffix}")
    print(f"\nDataset generation completed successfully!")

if __name__ == "__main__":
    main()
