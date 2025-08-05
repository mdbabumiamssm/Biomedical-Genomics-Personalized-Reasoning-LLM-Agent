"""
Model Manager for Dr. Dx
Handles communication with Ollama backend
"""

import requests
import json
from typing import Generator, Optional

class ModelManager:
    def __init__(self, model_name: str = "mistral:7b-instruct"):
        self.model_name = model_name
        self.base_url = "http://localhost:11434"
        self.timeout = 300  # 5 minutes timeout for long responses
        
    def test_connection(self) -> bool:
        """Test if Ollama is running and model is available"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                return any(m['name'] == self.model_name for m in models)
        except:
            return False
        return False
        
    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7) -> Generator[str, None, None]:
        """Generate streaming response from Ollama"""
        
        url = f"{self.base_url}/api/generate"
        
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": True,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_p": 0.9,
                "seed": -1
            }
        }
        
        try:
            response = requests.post(url, json=payload, stream=True, timeout=self.timeout)
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    try:
                        data = json.loads(line.decode('utf-8'))
                        if "response" in data:
                            yield data["response"]
                        if data.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue
                        
        except requests.exceptions.RequestException as e:
            yield f"Error communicating with Ollama: {str(e)}"
        except Exception as e:
            yield f"Unexpected error: {str(e)}"
