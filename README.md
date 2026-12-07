# Create a venv
python -m venv venv

# Activate — Windows CMD
venv\Scripts\activate

# Activate — Windows PowerShell
venv\Scripts\Activate.ps1

# Activate — macOS/Linux
source venv/bin/activate

# Deactivate
deactivate

# Streamlit run cmd
streamlit run .\mem0\st_mem.py

# Start Qdrant
docker compose -f rag/docker-compose.yml up -d

# Stop Qdrant
docker compose -f rag/docker-compose.yml down