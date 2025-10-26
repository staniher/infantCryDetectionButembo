# Import the argparse module to parse command-line arguments
import argparse
# Import the os module to work with filesystem paths and environment variables
import os
# Import the subprocess module to run external commands (kaggle CLI)
import subprocess

# Define the main entry point function
def main():
    # Create a command-line argument parser
    parser = argparse.ArgumentParser(description="Download a Kaggle dataset via Kaggle CLI.")
    # Add a required argument for the Kaggle dataset owner (e.g., 'staniherstaniher')
    parser.add_argument("--owner", required=True, help="Kaggle dataset owner")
    # Add a required argument for the Kaggle dataset name (e.g., 'uac-butembo-infant-cry')
    parser.add_argument("--dataset", required=True, help="Kaggle dataset slug")
    # Add an optional argument for the output directory where files will be extracted
    parser.add_argument("--out", default="data/raw", help="Output directory")
    # Parse the arguments from the command line
    args = parser.parse_args()

    # Build the full dataset identifier in the format expected by Kaggle CLI
    ds = f"{args.owner}/{args.dataset}"
    # Ensure the output directory exists
    os.makedirs(args.out, exist_ok=True)
    # Compose the Kaggle CLI command for downloading a dataset
    cmd = ["kaggle", "datasets", "download", "-d", ds, "-p", args.out, "--unzip"]
    # Run the command and check for errors
    subprocess.check_call(cmd)
    # Print a friendly message on success
    print(f"Downloaded {ds} to {args.out}")

# Execute main() when this file is run as a script
if __name__ == "__main__":
    main()
