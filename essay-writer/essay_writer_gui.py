"""Launch the course's essay writer GUI (ewriter + writer_gui from helper.py).

This is the notebook's "Essay Writer Interface" cell as a script:

    MultiAgent = ewriter()
    app = writer_gui(MultiAgent.graph)
    app.launch()

Run: uv run essay_writer_gui.py
     uv run essay_writer_gui.py --model gpt-5.4
Then open the URL it prints (http://127.0.0.1:7860).
"""

import argparse
import os
import warnings

# As in the notebook: hide warnings so the console only shows Gradio's output.
warnings.filterwarnings("ignore")

from helper import ewriter, writer_gui

if __name__ == "__main__":
    # Command line: an optional --model.
    default_model = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-m",
        "--model",
        default=default_model,
        help=f"OpenAI chat model (default: {default_model}, from OPENAI_MODEL)",
    )
    args = parser.parse_args()
    print(f"Model: {args.model}")

    # ewriter builds the essay writer graph; it pauses after every step
    # (interrupt_after) so the GUI can show and edit each step's output.
    MultiAgent = ewriter(model=args.model)
    # writer_gui wraps that graph in a Gradio app with tabs for the agent,
    # plan, research content, draft, critique and state snapshots.
    app = writer_gui(MultiAgent.graph)
    app.launch()
