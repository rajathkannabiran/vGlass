#!/usr/bin/env python3
"""
vGlass Setup Script
Initializes the project, installs dependencies, and prepares data.
"""

import os
import sys
import subprocess
import json

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ is required")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
    return True

def create_virtual_environment():
    """Create and activate virtual environment."""
    print("🐍 Setting up virtual environment...")
    
    # Try python3 first, then python
    python_cmd = "python3" if run_command("python3 --version", "Checking python3") else "python"
    
    # Create venv
    if not run_command(f"{python_cmd} -m venv venv", "Creating virtual environment"):
        return False
    
    print("✅ Virtual environment created: venv/")
    return True

def install_dependencies():
    """Install required Python packages in virtual environment."""
    print("📦 Installing dependencies in virtual environment...")
    
    # Determine activation command based on OS
    if os.name == 'nt':  # Windows
        pip_cmd = "venv\\Scripts\\pip"
        activate_cmd = "venv\\Scripts\\activate"
    else:  # macOS/Linux
        pip_cmd = "venv/bin/pip"
        activate_cmd = "source venv/bin/activate"
    
    # Upgrade pip first
    if not run_command(f"{pip_cmd} install --upgrade pip", "Upgrading pip"):
        return False
    
    # Install requirements
    if not run_command(f"{pip_cmd} install -r requirements.txt", "Installing Python packages"):
        return False
    
    print(f"\n💡 To activate virtual environment:")
    print(f"   {activate_cmd}")
    
    return True

def setup_directories():
    """Create necessary directories."""
    directories = [
        "data/glasses",
        "data/faces", 
        "data/processed",
        "experiments",
        "tests"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"📁 Created directory: {directory}")
    
    return True

def initialize_data():
    """Initialize sample data using virtual environment."""
    print("🎯 Initializing sample data...")
    
    # Determine Python command for venv
    if os.name == 'nt':  # Windows
        python_cmd = "venv\\Scripts\\python"
    else:  # macOS/Linux
        python_cmd = "venv/bin/python"
    
    # Create a simple data initialization script
    init_script = '''
    import sys
    sys.path.append("src")
    from utils.data_preparation import DataPreparation
    data_prep = DataPreparation("data")
    setup_result = data_prep.setup_project_data()
    print("Data initialization completed")
    '''
    
    # Write temporary script
    with open('temp_init.py', 'w') as f:
        f.write(init_script)
    
    try:
        # Run initialization with venv python
        if run_command(f"{python_cmd} temp_init.py", "Initializing sample data"):
            os.remove('temp_init.py')
            return True
        else:
            os.remove('temp_init.py')
            return False
    except Exception as e:
        if os.path.exists('temp_init.py'):
            os.remove('temp_init.py')
        print(f"❌ Data initialization failed: {e}")
        return False

def verify_setup():
    """Verify that everything is set up correctly."""
    print("🔍 Verifying setup...")
    
    # Check if key files exist
    key_files = [
        "venv/",
        "data/glasses/catalog.json", 
        "src/core/pipeline.py",
        "notebooks/vglass_main_experiment.ipynb"
    ]
    
    all_good = True
    for file_path in key_files:
        if os.path.exists(file_path):
            print(f"✅ {file_path}")
        else:
            print(f"❌ Missing: {file_path}")
            all_good = False
    
    # Check venv activation
    if os.name == 'nt':  # Windows
        venv_python = "venv\\Scripts\\python.exe"
    else:  # macOS/Linux
        venv_python = "venv/bin/python"
    
    if os.path.exists(venv_python):
        print(f"✅ Virtual environment Python: {venv_python}")
    else:
        print(f"❌ Virtual environment Python not found: {venv_python}")
        all_good = False
    
    return all_good

def main():
    """Main setup function."""
    print("🚀 vGlass Project Setup with Virtual Environment")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Setup directories
    if not setup_directories():
        print("❌ Directory setup failed")
        sys.exit(1)
    
    # Create virtual environment
    if not create_virtual_environment():
        print("❌ Virtual environment creation failed")
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Dependency installation failed")
        sys.exit(1)
    
    # Initialize data
    if not initialize_data():
        print("❌ Data initialization failed")
        sys.exit(1)
    
    # Verify setup
    if not verify_setup():
        print("❌ Setup verification failed")
        sys.exit(1)
    
    print("\n🎉 Setup completed successfully!")
    print("\n🔧 Virtual Environment Setup:")
    if os.name == 'nt':  # Windows
        print("   Activate: venv\\Scripts\\activate")
        print("   Deactivate: deactivate")
    else:  # macOS/Linux
        print("   Activate: source venv/bin/activate")
        print("   Deactivate: deactivate")
    
    print("\nNext steps:")
    print("1. Activate virtual environment (see above)")
    print("2. Open notebooks/vglass_main_experiment.ipynb in Jupyter")
    print("3. Run all cells to test the pipeline")
    print("4. Check experiments/ folder for results")
    print("\nTo start the API server:")
    print("cd src/api && python app.py")
    
    print("\n📊 Project Structure:")
    print("├── src/           # Source code modules")
    print("├── data/          # Datasets and glasses catalog") 
    print("├── notebooks/     # Jupyter experiments")
    print("├── experiments/   # Model results and metrics")
    print("└── config/        # Configuration files")

if __name__ == "__main__":
    main()