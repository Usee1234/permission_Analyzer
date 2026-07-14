#!/bin/bash
# =============================================================================
# Permission Analyzer - Linux Setup Script (for the new high-spec PC)
# Run this after cloning the repo on your Linux machine.
# =============================================================================

set -e

echo "=========================================="
echo " Permission Analyzer - Linux Setup"
echo "=========================================="

# Check prerequisites
echo ""
echo "[1/5] Checking prerequisites..."

if ! command -v docker &> /dev/null; then
    echo "  ❌ Docker not found. Install it first:"
    echo "     sudo apt install docker.io"
    echo "     sudo systemctl enable --now docker"
    echo "     sudo usermod -aG docker $USER"
    echo "     (then log out and back in)"
    exit 1
fi
echo "  ✅ Docker found: $(docker --version)"

# Check if running in WSL (not needed for native Linux)
if grep -qi microsoft /proc/version 2>/dev/null; then
    echo "  ⚠️  Running in WSL. For native Linux performance, use a real Linux install."
fi

# Build Docker image
echo ""
echo "[2/5] Building Docker image (this may take 5-10 minutes)..."
docker compose build
echo "  ✅ Docker image built successfully"

# Check for data files
echo ""
echo "[3/5] Checking data files..."
if [ -f "data/permission_db.json" ] && [ -f "data/apps_dataset.json" ]; then
    echo "  ✅ Data files found"
else
    echo "  ⚠️  Data files not found in ./data/"
    echo "     Copy them from your Windows PC:"
    echo "     Option A: USB drive — copy the 'data/' and 'db/' folders"
    echo "     Option B: SCP — scp -r user@windows-pc:/path/to/permission_analyzer/data ./data"
    echo "     Option C: Rebuild from scratch (see step 4)"
fi

# Normalize and index
echo ""
echo "[4/5] Normalizing data and building vector index..."
if [ -f "data/permission_db.json" ] && [ -f "data/apps_dataset.json" ]; then
    echo "  Running normalize_data.py..."
    docker compose run --rm app python tools/normalize_data.py
    echo "  Running index_vectors.py..."
    docker compose run --rm app python tools/index_vectors.py
    echo "  ✅ Data indexed successfully"
else
    echo "  ⚠️  Skipping — data files not present."
    echo "     Run these manually after copying data:"
    echo "     docker compose run --rm app python tools/normalize_data.py"
    echo "     docker compose run --rm app python tools/index_vectors.py"
fi

# Optional: Ollama setup
echo ""
echo "[5/5] Optional: Ollama setup"
if command -v ollama &> /dev/null; then
    echo "  ✅ Ollama found: $(ollama --version)"
    echo "     To pull a model: ollama pull phi3"
    echo "     Then run audits with:"
    echo "     docker compose run --rm --network host app python run_pipeline.py --apk apks/myapp.apk --model phi3"
else
    echo "  ℹ️  Ollama not installed. Install if you want LLM reasoning:"
    echo "     curl -fsSL https://ollama.ai/install.sh | sh"
    echo "     ollama pull phi3"
fi

echo ""
echo "=========================================="
echo " ✅ Setup complete!"
echo "=========================================="
echo ""
echo "Quick start:"
echo "  docker compose run --rm app python run_pipeline.py --help"
echo "  docker compose run --rm app python run_pipeline.py --apk apks/myapp.apk --skip-llm"
echo "  docker compose run --rm app python batch_audit.py --apk-dir apks/normal_apps"
echo ""
echo "With Ollama:"
echo "  docker compose run --rm --network host app python run_pipeline.py --apk apks/myapp.apk"
echo ""