"""
Chat Engine for Dr. Dx
Manages conversation context and memory
"""

from typing import List, Tuple, Optional
from core.model_manager import ModelManager
import gc

class ChatEngine:
    def __init__(self, model_name: str = "mistral:7b-instruct"):
        self.model = ModelManager(model_name)
        self.history: List[Tuple[str, str]] = []
        self.max_history = 5  # Keep last 5 exchanges
        self.system_prompt = """You are Dr. Dx, an advanced AI assistant specializing in:
- Bioinformatics and computational biology
- Next-generation sequencing (NGS) analysis
- Medical oncology and hematology research
- Scientific programming in Python and R
- Statistical analysis and machine learning

Provide detailed, accurate, and scientifically rigorous responses.
When providing code, ensure it is optimized and production-ready."""
    
    def get_response_stream(self, user_input: str, temperature: float = 0.7):
        """Get streaming response for user input"""
        
        # Build context-aware prompt
        prompt = self._build_prompt(user_input)
        
        # Track response for history
        full_response = ""
        
        # Stream tokens
        for chunk in self.model.generate(prompt, temperature=temperature):
            full_response += chunk
            yield chunk
        
        # Update history
        self.history.append((user_input, full_response))
        
        # Memory management
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
            gc.collect()  # Force garbage collection
    
    def get_response(self, user_input: str, temperature: float = 0.7) -> str:
        """Get complete response (non-streaming)"""
        
        response = ""
        for chunk in self.get_response_stream(user_input, temperature):
            response += chunk
        return response
    
    def _build_prompt(self, user_input: str) -> str:
        """Build prompt with system message and conversation history"""
        
        prompt_parts = [self.system_prompt]
        
        # Add conversation history (sliding window)
        if self.history:
            prompt_parts.append("\nConversation history:")
            for user_msg, assistant_msg in self.history[-3:]:  # Last 3 exchanges
                prompt_parts.append(f"\nUser: {user_msg}")
                prompt_parts.append(f"Assistant: {assistant_msg[:500]}...")  # Truncate long responses
        
        # Add current query
        prompt_parts.append(f"\nUser: {user_input}")
        prompt_parts.append("Assistant:")
        
        return "\n".join(prompt_parts)
    
    def clear_history(self):
        """Clear conversation history and free memory"""
        self.history = []
        gc.collect()
    
    def test_connection(self) -> bool:
        """Test if model is available"""
        return self.model.test_connection()
