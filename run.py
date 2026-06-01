# run.py
import subprocess
import sys
import os
import time
import webbrowser

def run_backend():
    """Start the Flask backend"""
    return subprocess.Popen([sys.executable, 'app.py'])

def run_frontend():
    """Start a simple HTTP server for the frontend"""
    return subprocess.Popen([sys.executable, '-m', 'http.server', '3000'])

if __name__ == '__main__':
    print("="*50)
    print("Starting Speech Emotion Recognition System")
    print("="*50)
    
    # Check if model exists
    if not os.path.exists('model/ser_dual_model.h5'):
        print("❌ Model not found! Please train the model first using your training script.")
        sys.exit(1)
    
    # Start backend
    print("\n🚀 Starting Flask backend on http://localhost:5000")
    backend_process = run_backend()
    time.sleep(3)  # Give backend time to start
    
    # Start frontend
    print("🌐 Starting frontend server on http://localhost:3000")
    frontend_process = run_frontend()
    time.sleep(2)
    
    # Open browser
    print("📱 Opening browser...")
    webbrowser.open('http://localhost:3000')
    
    print("\n✅ System is ready!")
    print("📌 Press Ctrl+C to stop all servers\n")
    
    try:
        backend_process.wait()
    except KeyboardInterrupt:
        print("\n\n🛑 Shutting down servers...")
        backend_process.terminate()
        frontend_process.terminate()
        print("✅ Servers stopped")