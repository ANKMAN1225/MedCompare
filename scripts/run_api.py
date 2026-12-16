import sys
from pathlib import Path
import uvicorn
import logging

# Add src/ to Python path
src_path = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(src_path))

from medcompare.config import get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

if __name__ == "__main__":
    settings = get_settings()
    
    uvicorn.run(
        "medcompare.api.app:create_app",
        host=settings.api_host,
        port=settings.api_port,
        factory=True,
        reload=False,  # Set to True for development if you have watchfiles
    )
