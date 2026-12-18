
import subprocess
import shutil
from pathlib import Path
import re


# --------------------------------------------------
# Configuration
# --------------------------------------------------

# Project directory (where numsim_parallel is located)
build_dir = Path("../WS26-NumSim-UE/build").resolve()

# Simulation executable
executable = build_dir / "numsim_parallel"

# Directory where the simulation writes its output files
output_dir = build_dir / "out"

# Directory where the final VTI files should be stored
destination_dir = Path("generated_data").resolve()


def run_simulation_with_reynolds_number(re_number):

    print("\n" + "=" * 20)
    print(f"Starting simulation for Re = {re_number}")
    print("=" * 20)
    
    # Run simulation
    subprocess.run(
        [str(executable), str(re_number)],
        cwd=build_dir,
        check=True
    )
    
    print(f"Simulation for Re = {re_number} finished.")
    
    # --------------------------------------------------
    # Find the last output file
    # --------------------------------------------------
    
    pattern = re.compile(r"output_(\d+)\.vti")
    
    output_files = []
    
    for file in output_dir.glob("output_*.vti"):
        match = pattern.fullmatch(file.name)
    
        if match:
            timestep = int(match.group(1))
            output_files.append((timestep, file))
    
    if not output_files:
        raise FileNotFoundError(
            f"No VTI output files found in {output_dir}"
        )
    
    # Select file with highest timestep
    last_timestep, last_file = max(
        output_files,
        key=lambda item: item[0]
    )
    
    print(f"Last output file: {last_file.name}")
    
    # --------------------------------------------------
    # Copy and rename final output
    # --------------------------------------------------
    
    destination_file = (
        destination_dir / f"output_Re_{re_number}.vti"
    )
    
    shutil.copy2(last_file, destination_file)
    
    print(f"Copied to: {destination_file}")
    
    # --------------------------------------------------
    # Delete original output directory
    # --------------------------------------------------
    
    shutil.rmtree(output_dir)
    
    print("Original output directory deleted.")


# --------------------------------------------------
# Run simulations
# --------------------------------------------------

re_number = 500

while re_number <= 1500:
    run_simulation_with_reynolds_number(re_number)
    re_number += 10
        

print("\n" + "=" * 20)
print("All simulations completed successfully!")
print("=" * 20)