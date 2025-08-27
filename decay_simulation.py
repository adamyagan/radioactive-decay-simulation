# decay_simulation.py
import numpy as np
import matplotlib.pyplot as plt

# SIMULATION PARAMETERS
N0 = 1000  # Initial number of atoms
half_life = 10.0  # Half-life in time units
time_steps = 50  # Number of time steps for the simulation
lamba_val = np.log(2)/half_life  # Decay constant

# Initialize arrays to store our results
time_steps = np.arange(0, time_steps) # Create an array of time steps
remaining_atoms = np.zeros(len(time_steps)) # Initialize an array to hold the number of remaining atoms
remaining_atoms[0] = N0 # Set initial number of atoms

# Random number generator for consistency
rng = np.random.default_rng(seed=42)  # Random number generator for reproducibility

# ===== MONTE CARLO SIMULATION =====
# We start with all atoms undecayed
atoms_undecayed = np.ones(N0, dtype=bool) # Track undecayed atoms

for t in range(1, len(time_steps)):
    # For each UNDECAYED atom, generate a random number between 0 and 1.
    # The probability of decay in this time step is: p = 1 - exp(-lambda * dt)
    # Since our time step is 1, dt=1, so we use p = 1 - exp(-lambda_val)
    random_numbers = rng.random(size=atoms_undecayed.sum())  # Generate random numbers for undecayed atoms

    # Check which atoms decay in this step: if random number < probability
    decays_this_step = (random_numbers < (1 - np.exp(-lamba_val)))

    # Mark those atoms as decayed (set them to False)
    # We apply this mask only to the indices that are currently undecayed
    atoms_undecayed[atoms_undecayed] = ~decays_this_step

    # Count how many atoms are left and store the result
    remaining_atoms[t] = np.sum(atoms_undecayed)

# ===== THEORETICAL RESULT =====
# Calculate the exact exponential decay curve for comparison
theoretical_remaining = N0 * np.exp(-lamba_val * time_steps)

# ===== PLOTTING THE RESULTS =====
plt.figure(figsize=(10, 6))
plt.plot(time_steps, remaining_atoms, '-b', label='Monte Carlo Simulation') # Plots the simulation result as a blue line
plt.plot(time_steps, theoretical_remaining, '--r', label='Theoretical Decay (N₀e^(-λt))') # Plots the theoretical result as a dashed red line
plt.xlabel('Time (arbitrary units)')
plt.ylabel('Number of Atoms Remaining')
plt.title('Monte Carlo Simulation for Radioactive Decay of Arbitrary Element')
plt.legend()
plt.grid(True) #adds grid lines to the plot
plt.show()

# Print the half-life we simulated for a quick check
print(f"Simulated half-life (approximate): Time where N ~ {N0/2} is t = {np.where(remaining_atoms < N0//2)[0][0]}")
print("Actual half-life was set to:", half_life)