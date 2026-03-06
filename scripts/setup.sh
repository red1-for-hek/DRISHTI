#!/bin/bash
# DRISHTI Setup Script
# Run this in GitHub Codespaces to set up the backend

echo "=============================="
echo "  DRISHTI Backend Setup"
echo "=============================="

# Install Python dependencies
cd /workspaces/DRISHTI/backend
pip install -r requirements.txt

echo ""
echo "Setup complete!"
echo ""
echo "To start the backend:"
echo "  cd /workspaces/DRISHTI"
echo "  uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000"
echo ""
echo "Then open: http://localhost:8000"
echo "API docs:  http://localhost:8000/docs"
