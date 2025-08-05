"""
Web Interface for Dr. Dx
Gradio‑based UI with streaming support
"""

import gradio as gr
from core.chat_engine import ChatEngine
import psutil
import torch


class WebInterface:
    """Encapsulates the Gradio UI for the Dr. Dx assistant."""

    def __init__(self) -> None:
        # Initialize the chat engine
        self.chat_engine = ChatEngine()

    def respond(self, message: str, chat_history: list, temperature: float):
        """Handle streaming responses from the underlying model.

        The Gradio `Chatbot` component with `type="messages"` expects a list
        of dictionaries with `role` and `content` keys. This handler builds
        messages in that format and streams partial assistant responses.
        """
        # If no message was provided, simply return the current history
        if not message:
            return "", chat_history

        # Initialize the streaming response buffer
        assistant_response = ""

        # Stream chunks from the model and accumulate them
        for chunk in self.chat_engine.get_response_stream(message, temperature):
            assistant_response += chunk
            # Construct a provisional history with the current user message
            # and the partial assistant response. We append two dicts: one
            # representing the user input and one representing the assistant
            # response so far.
            provisional_history = chat_history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": assistant_response},
            ]
            # Yield the updated history; the textbox is cleared by returning ""
            yield "", provisional_history

        # After streaming completes, finalize the history by appending the
        # completed user and assistant messages to the original history
        chat_history = chat_history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": assistant_response},
        ]
        yield "", chat_history

    def get_system_status(self) -> str:
        """Return a human‑readable summary of system resource usage."""
        ram = psutil.virtual_memory()
        status_lines = [
            f"RAM: {ram.percent:.1f}% used",
            f"Available: {ram.available / (1024**3):.1f} GB",
        ]

        # If a CUDA‑compatible GPU is available, report GPU stats as well
        if torch.cuda.is_available():
            gpu_mem = torch.cuda.get_device_properties(0)
            allocated = torch.cuda.memory_allocated(0) / (1024**3)
            status_lines.extend([
                f"GPU: {gpu_mem.name}",
                f"VRAM: {allocated:.1f}/{gpu_mem.total_memory/(1024**3):.1f} GB",
            ])
        return "\n".join(status_lines)

    def create_interface(self) -> gr.Blocks:
        """Construct and return the Gradio Blocks interface."""
        with gr.Blocks(title="Dr. Dx - Medical AI Assistant", theme=gr.themes.Soft()) as interface:
            # Header section
            gr.Markdown(
                """
                # 🔬 Dr. Dx - Biomedical AI Assistant
                ### Specialized in Bioinformatics, NGS Analysis, and Medical Research
                **Optimized for RTX 3060 Ti (8 GB VRAM)**
                """
            )

            with gr.Row():
                # Left column containing the chat UI
                with gr.Column(scale=3):
                    # Use OpenAI‑style messages to avoid deprecation warnings
                    chatbot = gr.Chatbot(
                        height=500,
                        show_label=False,
                        elem_id="chatbot",
                        type="messages",
                        value=[],  # Initialize with an empty list of messages
                    )
                    # User input box
                    msg = gr.Textbox(
                        label="Your Question",
                        placeholder=(
                            "Ask about bioinformatics, NGS analysis, medical research, "
                            "or scientific programming..."
                        ),
                        lines=2,
                    )
                    # Controls for sending, clearing and temperature
                    with gr.Row():
                        submit = gr.Button("Send", variant="primary", scale=1)
                        clear = gr.Button("Clear History", scale=1)
                        temperature = gr.Slider(
                            minimum=0.1,
                            maximum=1.0,
                            value=0.7,
                            step=0.1,
                            label="Temperature",
                            scale=2,
                        )

                # Right column containing system status and example queries
                with gr.Column(scale=1):
                    gr.Markdown("### 📊 System Status")
                    status = gr.Textbox(
                        label="Resources",
                        value=self.get_system_status(),
                        lines=4,
                        interactive=False,
                    )
                    gr.Markdown("### 💡 Example Queries")
                    gr.Examples(
                        examples=[
                            "Explain the workflow for single‑cell RNA‑seq analysis",
                            "Write Python code to parse a VCF file",
                            "What are the key quality metrics for RNA‑seq data?",
                            "How to perform differential expression analysis with DESeq2?",
                            "Explain batch effect correction in scRNA‑seq",
                        ],
                        inputs=msg,
                    )

            # Register event handlers for chat submission and history clearing
            submit.click(
                self.respond,
                inputs=[msg, chatbot, temperature],
                outputs=[msg, chatbot],
                show_progress=True,
            )
            # Support Enter key submission from the input textbox
            msg.submit(
                self.respond,
                inputs=[msg, chatbot, temperature],
                outputs=[msg, chatbot],
                show_progress=True,
            )
            # Clear history handler
            clear.click(
                # Clearing resets the chat history on the backend and empties
                # the displayed conversation on the frontend. When using
                # `type="messages"`, the history should be an empty list of
                # message dicts.
                lambda: (self.chat_engine.clear_history(), []),
                outputs=[chatbot],
            )

            # Create an invisible timer to periodically refresh the system status.
            # In Gradio 5, the `every` parameter on event listeners was removed,
            # so we schedule updates using a Timer component instead.
            update_timer = gr.Timer(5.0, active=True, render=False)
            update_timer.tick(self.get_system_status, inputs=None, outputs=status)

        return interface

    def launch(self, port: int = 7860, share: bool = False) -> None:
        """Launch the Gradio app on the specified port."""
        # Ensure the backend model is available before starting the server
        if not self.chat_engine.test_connection():
            print("❌ Error: Cannot connect to Ollama or model not found")
            print("Please ensure:")
            print("1. Ollama is running: ollama serve")
            print("2. Model is pulled: ollama pull mistral:7b-instruct")
            return

        interface = self.create_interface()

        print("\n" + "=" * 50)
        print("🔬 Dr. Dx is ready!")
        print(f"🌐 Open browser to: http://localhost:{port}")
        print("Press Ctrl+C to stop")
        print("=" * 50 + "\n")

        interface.launch(
            server_port=port,
            server_name="0.0.0.0",
            share=share,
            quiet=True,
        )
