"""
Entry point for the policy chatbot.

Usage:
    python run_chatbot.py <session_name> <model_name> <question>

Example:
    python run_chatbot.py session_001 gpt-4o "How many sick leaves do I get?"
"""

import sys
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from config.loader import load_config
from chatbot.chain import build_chain


def main():
    if len(sys.argv) != 4:
        print("Usage: python run_chatbot.py <session_name> <model_name> <question>")
        sys.exit(1)

    session_name, model_name, question = sys.argv[1], sys.argv[2], sys.argv[3]

    cfg   = load_config()
    chain = build_chain(cfg, model_name)

    config   = {"configurable": {"session_id": session_name}}
    response = chain.invoke({"question": question}, config=config)

    print(response["answer"])
    return response["answer"]


if __name__ == "__main__":
    main()