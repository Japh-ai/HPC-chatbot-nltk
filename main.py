"""Command-line HPC assistant.

Ask a question in English, or attach a terminal screenshot with:
    /image path/to/screenshot.png [optional question]
Type 'quit' to exit.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.assistant import HPCAssistant  # noqa: E402


def parse(user_input):
    """Split '/image <path> [question]' into (path, question). Paths with spaces go in double quotes."""
    rest = user_input[len("/image"):].strip()
    if rest.startswith('"'):
        path, _, text = rest[1:].partition('"')
    else:
        path, _, text = rest.partition(" ")
    return Path(path), text.strip()


def main():
    print("Loading models...")
    assistant = HPCAssistant(root=ROOT)
    print("HPC Assistant is ready! Ask a question, attach a screenshot with /image <path> [question], "
          "or type 'quit' to exit.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            print("Bot: Goodbye!")
            break

        image, text = None, user_input
        if user_input.startswith("/image"):
            image, text = parse(user_input)
            if not image.is_file():
                print(f"Bot: I can't find the file {image}")
                continue

        result = assistant.respond(text=text or None, image=image)
        print("Bot:", result["reply"])
        if result["image_class"]:
            print(f"     [screenshot: {result['image_class']} ({result['image_confidence']:.0%})]")


if __name__ == "__main__":
    main()
